from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import signal
from torch import nn
from torch.nn.utils.parametrize import register_parametrization

# FBCNet follows github.com/ravikiran-mane/FBCNet (MIT). ATCNet follows the
# Braindecode ATCNet port (BSD-3-Clause), itself based on EEG-ATCNet.

FBCNET_BANDS: tuple[tuple[float, float], ...] = tuple(
    (float(low), float(low + 4)) for low in range(4, 40, 4)
)
FBCNET_FILTER_ALLOWANCE_HZ = 2.0
FBCNET_STOPBAND_ATTENUATION_DB = 30.0
FBCNET_PASSBAND_ATTENUATION_DB = 3.0


def fbcnet_filterbank(x: np.ndarray, sfreq: float) -> np.ndarray:
    """Apply the causal Chebyshev-II filter bank used by the FBCNet authors."""
    values = np.asarray(x, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError(f"FBCNet filter-bank input must be [trial, channel, time], got {values.shape}")
    nyquist = float(sfreq) / 2.0
    filtered = np.empty((*values.shape, len(FBCNET_BANDS)), dtype=np.float32)
    for band_index, (low, high) in enumerate(FBCNET_BANDS):
        passband = np.asarray([low, high], dtype=float) / nyquist
        stopband = np.asarray(
            [low - FBCNET_FILTER_ALLOWANCE_HZ, high + FBCNET_FILTER_ALLOWANCE_HZ],
            dtype=float,
        ) / nyquist
        order, stop = signal.cheb2ord(
            passband,
            stopband,
            FBCNET_PASSBAND_ATTENUATION_DB,
            FBCNET_STOPBAND_ATTENUATION_DB,
        )
        numerator, denominator = signal.cheby2(
            order,
            FBCNET_STOPBAND_ATTENUATION_DB,
            stop,
            btype="bandpass",
        )
        band_values = signal.lfilter(numerator, denominator, values, axis=-1)
        filtered[..., band_index] = band_values.astype(np.float32, copy=False)
    return filtered


class _RenormConv2d(nn.Conv2d):
    def __init__(self, *args: Any, max_norm: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_norm = float(max_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.copy_(self.weight.renorm(p=2, dim=0, maxnorm=self.max_norm))
        return super().forward(x)


class _RenormLinear(nn.Linear):
    def __init__(self, *args: Any, max_norm: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_norm = float(max_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.copy_(self.weight.renorm(p=2, dim=0, maxnorm=self.max_norm))
        return super().forward(x)


class _ATCMaxNorm(nn.Module):
    def __init__(self, max_norm: float, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.max_norm = float(max_norm)
        self.epsilon = float(epsilon)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        norm = weight.norm(2, dim=0, keepdim=True)
        denominator = norm.clamp(min=self.max_norm / 2.0)
        numerator = denominator.clamp(max=self.max_norm)
        return weight * numerator / (denominator + self.epsilon)

    def right_inverse(self, weight: torch.Tensor) -> torch.Tensor:
        norm = weight.norm(2, dim=0, keepdim=True)
        denominator = norm.clamp(min=self.max_norm / 2.0)
        numerator = denominator.clamp(max=self.max_norm)
        scale = numerator / (denominator + self.epsilon)
        return weight / scale


class _ATCMaxNormLinear(nn.Linear):
    """Exact local equivalent of Braindecode 1.5 MaxNormLinear."""

    def __init__(self, *args: Any, max_norm: float, epsilon: float = 1e-5, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_norm = float(max_norm)
        self.epsilon = float(epsilon)
        register_parametrization(self, "weight", _ATCMaxNorm(self.max_norm, self.epsilon))


class _LogVar(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.var(dim=self.dim, keepdim=True)
        return torch.log(torch.clamp(variance, min=1e-6, max=1e6))


class FBCNet(nn.Module):
    """Complete FBCNet architecture operating on author-style multiview input."""

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        n_outputs: int = 2,
        n_bands: int = 9,
        n_filters_spatial: int = 32,
        stride_factor: int = 4,
        cnn_max_norm: float = 2.0,
        linear_max_norm: float = 0.5,
    ) -> None:
        super().__init__()
        if n_times % stride_factor != 0:
            raise ValueError(f"n_times={n_times} must be divisible by stride_factor={stride_factor}")
        self.n_chans = int(n_chans)
        self.n_times = int(n_times)
        self.n_bands = int(n_bands)
        self.n_filters_spatial = int(n_filters_spatial)
        self.stride_factor = int(stride_factor)
        self.spatial_conv = nn.Sequential(
            _RenormConv2d(
                in_channels=self.n_bands,
                out_channels=self.n_filters_spatial * self.n_bands,
                kernel_size=(self.n_chans, 1),
                groups=self.n_bands,
                max_norm=cnn_max_norm,
            ),
            nn.BatchNorm2d(self.n_filters_spatial * self.n_bands),
            nn.SiLU(),
        )
        self.temporal_layer = _LogVar(dim=3)
        self.final_layer = _RenormLinear(
            self.n_filters_spatial * self.n_bands * self.stride_factor,
            n_outputs,
            max_norm=linear_max_norm,
        )
        self.out_fun = nn.LogSoftmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[-1] != self.n_bands:
            raise ValueError(
                f"FBCNet input must be [batch, channel, time, {self.n_bands}], got {tuple(x.shape)}"
            )
        x = x.permute(0, 3, 1, 2)
        x = self.spatial_conv(x)
        x = x.reshape(x.shape[0], x.shape[1], self.stride_factor, self.n_times // self.stride_factor)
        x = self.temporal_layer(x)
        x = torch.flatten(x, start_dim=1)
        return self.out_fun(self.final_layer(x))


class _CausalConv1d(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        self.causal_padding = (kernel_size - 1) * dilation
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.causal_padding,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = super().forward(x)
        return output[..., : -self.causal_padding] if self.causal_padding else output


class _MHA(nn.Module):
    def __init__(
        self,
        input_dim: int = 32,
        head_dim: int = 8,
        output_dim: int = 32,
        num_heads: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.embed_dim = self.head_dim * self.num_heads
        self.fc_q = nn.Linear(self.input_dim, self.embed_dim)
        self.fc_k = nn.Linear(self.input_dim, self.embed_dim)
        self.fc_v = nn.Linear(self.input_dim, self.embed_dim)
        self.fc_o = nn.Linear(self.embed_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        batch_size = query.shape[0]
        query = self.fc_q(query)
        key = self.fc_k(key)
        value = self.fc_v(value)
        query_heads = torch.cat(query.split(self.head_dim, dim=-1), dim=0)
        key_heads = torch.cat(key.split(self.head_dim, dim=-1), dim=0)
        value_heads = torch.cat(value.split(self.head_dim, dim=-1), dim=0)
        weights = torch.softmax(
            query_heads.bmm(key_heads.transpose(-2, -1)) / math.sqrt(self.head_dim),
            dim=-1,
        )
        attended = torch.cat(weights.bmm(value_heads).split(batch_size, dim=0), dim=-1)
        return self.dropout(self.fc_o(attended))


class _AttentionBlock(nn.Module):
    def __init__(
        self,
        in_features: int = 32,
        head_dim: int = 8,
        num_heads: int = 2,
        attention_dropout: float = 0.5,
        residual_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(in_features, eps=1e-6)
        self.mha = _MHA(in_features, head_dim, in_features, num_heads, attention_dropout)
        self.residual_dropout = nn.Dropout(residual_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        normalized = self.layer_norm(x)
        output = x + self.residual_dropout(self.mha(normalized, normalized, normalized))
        return output.transpose(1, 2)


class _TCNResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_filters: int = 32,
        kernel_size: int = 4,
        dilation: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.conv1 = _CausalConv1d(in_channels, n_filters, kernel_size, dilation)
        nn.init.kaiming_uniform_(self.conv1.weight)
        self.bn1 = nn.BatchNorm1d(n_filters)
        self.activation1 = nn.ELU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = _CausalConv1d(n_filters, n_filters, kernel_size, dilation)
        nn.init.kaiming_uniform_(self.conv2.weight)
        self.bn2 = nn.BatchNorm1d(n_filters)
        self.activation2 = nn.ELU()
        self.drop2 = nn.Dropout(dropout)
        self.residual_projection = (
            nn.Conv1d(in_channels, n_filters, kernel_size=1, padding="same")
            if in_channels != n_filters
            else nn.Identity()
        )
        self.out_activation = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.drop1(self.activation1(self.bn1(self.conv1(x))))
        output = self.drop2(self.activation2(self.bn2(self.conv2(output))))
        return self.out_activation(self.residual_projection(x) + output)


class _ATCConvBlock(nn.Module):
    def __init__(
        self,
        n_chans: int,
        n_filters: int = 16,
        depth_multiplier: int = 2,
        kernel_length_1: int = 64,
        kernel_length_2: int = 16,
        pool_size_1: int = 8,
        pool_size_2: int = 7,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        n_depth_filters = n_filters * depth_multiplier
        self.conv1 = nn.Conv2d(
            1,
            n_filters,
            kernel_size=(kernel_length_1, 1),
            padding="same",
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(n_filters, eps=1e-4)
        self.conv2 = nn.Conv2d(
            n_filters,
            n_depth_filters,
            kernel_size=(1, n_chans),
            groups=n_filters,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(n_depth_filters, eps=1e-4)
        self.activation2 = nn.ELU()
        self.pool2 = nn.AvgPool2d(kernel_size=(pool_size_1, 1))
        self.drop2 = nn.Dropout2d(dropout)
        self.conv3 = nn.Conv2d(
            n_depth_filters,
            n_depth_filters,
            kernel_size=(kernel_length_2, 1),
            padding="same",
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(n_depth_filters, eps=1e-4)
        self.activation3 = nn.ELU()
        self.pool3 = nn.AvgPool2d(kernel_size=(pool_size_2, 1))
        self.drop3 = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(self.conv1(x))
        x = self.drop2(self.pool2(self.activation2(self.bn2(self.conv2(x)))))
        return self.drop3(self.pool3(self.activation3(self.bn3(self.conv3(x)))))


class ATCNet(nn.Module):
    """Complete five-window ATCNet with independent attention and TCN branches."""

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        n_outputs: int = 2,
        conv_filters: int = 16,
        depth_multiplier: int = 2,
        kernel_length_1: int = 64,
        kernel_length_2: int = 16,
        pool_size_1: int = 8,
        pool_size_2: int = 7,
        conv_dropout: float = 0.3,
        n_windows: int = 5,
        head_dim: int = 8,
        num_heads: int = 2,
        attention_dropout: float = 0.5,
        tcn_depth: int = 2,
        tcn_kernel_size: int = 4,
        tcn_dropout: float = 0.3,
        concat: bool = False,
        classifier_max_norm: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_chans = int(n_chans)
        self.n_times = int(n_times)
        self.n_windows = int(n_windows)
        self.concat = bool(concat)
        self.f2 = int(conv_filters * depth_multiplier)
        self.tc = int(n_times / (pool_size_1 * pool_size_2))
        self.tw = self.tc - self.n_windows + 1
        if self.tw < 1:
            raise ValueError("ATCNet convolutional output is too short for the configured windows")
        self.conv_block = _ATCConvBlock(
            n_chans=n_chans,
            n_filters=conv_filters,
            depth_multiplier=depth_multiplier,
            kernel_length_1=kernel_length_1,
            kernel_length_2=kernel_length_2,
            pool_size_1=pool_size_1,
            pool_size_2=pool_size_2,
            dropout=conv_dropout,
        )
        self.attention_blocks = nn.ModuleList(
            [
                _AttentionBlock(
                    self.f2,
                    head_dim,
                    num_heads,
                    attention_dropout,
                    residual_dropout=0.3,
                )
                for _ in range(self.n_windows)
            ]
        )
        self.temporal_conv_nets = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        _TCNResidualBlock(
                            in_channels=self.f2,
                            n_filters=self.f2,
                            kernel_size=tcn_kernel_size,
                            dilation=2**depth_index,
                            dropout=tcn_dropout,
                        )
                        for depth_index in range(tcn_depth)
                    ]
                )
                for _ in range(self.n_windows)
            ]
        )
        classifier_inputs = self.f2 * self.n_windows if self.concat else self.f2
        classifier_count = 1 if self.concat else self.n_windows
        self.final_layers = nn.ModuleList(
            [
                _ATCMaxNormLinear(
                    classifier_inputs,
                    n_outputs,
                    max_norm=classifier_max_norm,
                )
                for _ in range(classifier_count)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"ATCNet input must be [batch, channel, time], got {tuple(x.shape)}")
        features = self.conv_block(x.unsqueeze(1).permute(0, 1, 3, 2))
        features = features.reshape(x.shape[0], self.f2, self.tc)
        window_outputs: list[torch.Tensor] = []
        for index, (attention, tcn) in enumerate(zip(self.attention_blocks, self.temporal_conv_nets)):
            window = features[..., index : index + self.tw]
            window_feature = tcn(attention(window))[..., -1]
            if not self.concat:
                window_feature = self.final_layers[index](window_feature)
            window_outputs.append(window_feature)
        if self.concat:
            return self.final_layers[0](torch.cat(window_outputs, dim=1))
        return torch.stack(window_outputs, dim=0).mean(dim=0)


def modern_architecture_metadata(method: str, sfreq: float) -> dict[str, Any]:
    if method == "fbcnet":
        return {
            "implementation_source": "Mane et al. official FBCNet code (MIT), locally ported",
            "bands_hz": [list(band) for band in FBCNET_BANDS],
            "filter_design": "Chebyshev-II causal lfilter; 3 dB passband; 30 dB stopband; 2 Hz allowance",
            "n_filters_spatial_per_band": 32,
            "activation": "SiLU (official-code choice)",
            "temporal_aggregation": "LogVar",
            "stride_factor": 4,
            "cnn_max_norm": 2.0,
            "classifier_max_norm": 0.5,
            "model_input_shape": "batch,channel,time,band",
        }
    if method == "atcnet":
        return {
            "implementation_source": "ATCNet official architecture via Braindecode 1.5 BSD port, locally ported",
            "conv_filters_f1": 16,
            "depth_multiplier": 2,
            "feature_maps_f2": 32,
            "temporal_kernel_samples": [64, 16],
            "temporal_kernel_reference": "Braindecode 1.5 ATCNet reference defaults; no sample-domain rescaling",
            "pool_sizes": [8, 7],
            "n_windows": 5,
            "attention_heads": 2,
            "attention_head_dim": 8,
            "attention_dropout": 0.5,
            "tcn_depth": 2,
            "tcn_kernel_size": 4,
            "tcn_dilations": [1, 2],
            "conv_tcn_dropout": 0.3,
            "window_aggregation": "mean of five independently classified window logits",
            "classifier_max_norm": 0.25,
            "classifier_max_norm_axis": "input-feature columns, matching Braindecode 1.5 MaxNormLinear",
            "sampling_rate": float(sfreq),
        }
    return {}
