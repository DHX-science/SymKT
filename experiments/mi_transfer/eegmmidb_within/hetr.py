from __future__ import annotations

import math
from typing import Any

import numpy as np

from .hesd import EEGMMIDB_LEFT_RIGHT_PAIRS, EEGMMIDB_MIDLINE, _channel_indices, reflect_eeg


HETR_VARIANTS: tuple[str, ...] = ("hetr",)
HETR_BAND_RANGE_HZ: tuple[float, float] = (6.0, 40.0)
HETR_INITIAL_CENTERS_HZ: tuple[float, ...] = (6.5, 9.0, 12.0, 16.0, 20.0, 25.0, 31.0, 38.5)
HETR_INITIAL_BANDWIDTHS_HZ: tuple[float, ...] = (2.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 5.0)
HETR_INITIAL_TEMPORAL_CENTERS: tuple[float, ...] = (0.12, 0.35, 0.62, 0.88)
HETR_TEMPORAL_ROLES: tuple[str, ...] = (
    "early_response",
    "erd_formation",
    "sustained_activity",
    "late_rebound",
)


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(float(value)))


def _ordered_parameter_initialization(values: tuple[float, ...], low: float, high: float):
    import torch

    normalized = [(float(value) - low) / (high - low) for value in values]
    edges = [0.0, *normalized, 1.0]
    gaps = [max(edges[index + 1] - edges[index], 1e-4) for index in range(len(edges) - 1)]
    return torch.tensor([_inverse_softplus(value) for value in gaps], dtype=torch.float32)


class ConstrainedAnalyticFilterBank:
    """Namespace for the learnable ordered quadrature Gabor filter bank."""

    @staticmethod
    def build(sfreq: float, n_bands: int = 8, kernel_size: int = 129):
        import torch
        import torch.nn.functional as functional

        if n_bands != len(HETR_INITIAL_CENTERS_HZ):
            raise ValueError("HETR uses exactly eight ordered analytic bands")
        if kernel_size % 2 != 1:
            raise ValueError("Analytic filter kernel_size must be odd")

        class AnalyticFilterBank(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sfreq = float(sfreq)
                self.n_bands = int(n_bands)
                self.kernel_size = int(kernel_size)
                self.raw_center_gaps = torch.nn.Parameter(
                    _ordered_parameter_initialization(
                        HETR_INITIAL_CENTERS_HZ,
                        HETR_BAND_RANGE_HZ[0],
                        HETR_BAND_RANGE_HZ[1],
                    )
                )
                bandwidth_fraction = [
                    (value - 1.25) / (7.0 - 1.25) for value in HETR_INITIAL_BANDWIDTHS_HZ
                ]
                self.raw_bandwidths = torch.nn.Parameter(
                    torch.tensor(
                        [math.log(value / (1.0 - value)) for value in bandwidth_fraction],
                        dtype=torch.float32,
                    )
                )
                sample_offsets = (
                    torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
                ) / float(sfreq)
                self.register_buffer("sample_offsets", sample_offsets, persistent=True)

            def band_centers_hz(self):
                gaps = functional.softplus(self.raw_center_gaps) + 1e-4
                cumulative = torch.cumsum(gaps, dim=0)[:-1]
                low, high = HETR_BAND_RANGE_HZ
                return low + (high - low) * cumulative / gaps.sum()

            def bandwidths_hz(self):
                return 1.25 + (7.0 - 1.25) * torch.sigmoid(self.raw_bandwidths)

            def analytic_kernels(self):
                centers = self.band_centers_hz()[:, None]
                bandwidths = self.bandwidths_hz()[:, None]
                time = self.sample_offsets[None].to(dtype=centers.dtype)
                envelope = torch.exp(-0.5 * (2.0 * math.pi * bandwidths * time).square())
                phase = 2.0 * math.pi * centers * time
                real = envelope * torch.cos(phase)
                imaginary = envelope * torch.sin(phase)
                real = real - real.mean(dim=-1, keepdim=True)
                imaginary = imaginary - imaginary.mean(dim=-1, keepdim=True)
                real = real / real.square().sum(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
                imaginary = imaginary / imaginary.square().sum(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
                return torch.stack((real, imaginary), dim=1).reshape(2 * self.n_bands, 1, -1)

            def forward(self, x):
                if x.ndim != 3:
                    raise ValueError(f"Analytic filter bank expected [batch, channel, time], got {tuple(x.shape)}")
                batch, channels, times = x.shape
                values = x.reshape(batch * channels, 1, times)
                padding = self.kernel_size // 2
                values = functional.pad(values, (padding, padding), mode="reflect")
                values = functional.conv1d(values, self.analytic_kernels())
                values = values.reshape(batch, channels, self.n_bands, 2, times)
                power = values.square().sum(dim=3)
                power = power.permute(0, 2, 1, 3).contiguous()
                power = power.reshape(batch * self.n_bands * channels, 1, times)
                power = functional.avg_pool1d(power, kernel_size=8, stride=8)
                power = power.reshape(batch, self.n_bands, channels, -1)
                return torch.log(power.clamp_min(1e-6))

        return AnalyticFilterBank()


def build_hetr_model(
    n_chans: int,
    n_times: int,
    sfreq: float,
    encoder_variant: str = "hetr",
):
    import torch
    import torch.nn.functional as functional

    if encoder_variant not in HETR_VARIANTS:
        raise ValueError(f"Unknown HETR variant {encoder_variant!r}")
    if n_chans != 64 or n_times != 640 or not np.isclose(float(sfreq), 160.0):
        raise ValueError(
            "HETR is registered only for the frozen EEGMMIDB input "
            f"[64, 640] at 160 Hz, got [{n_chans}, {n_times}] at {sfreq} Hz"
        )

    left_indices, right_indices, midline_indices = _channel_indices()
    n_bands = 8
    spatial_projections = 4
    stream_channels = n_bands * spatial_projections
    n_transport_half_channels = 12
    n_context_channels = 8
    temporal_tokens = 4

    class ChannelRMSNorm(torch.nn.Module):
        def __init__(self, channels: int, epsilon: float = 1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(channels))
            self.epsilon = float(epsilon)

        def forward(self, value):
            scale = value.square().mean(dim=1, keepdim=True).add(self.epsilon).rsqrt()
            return value * scale * self.weight[None, :, None]

    class StreamBlock(torch.nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.depthwise = torch.nn.Conv1d(
                channels, channels, kernel_size=7, padding=3, groups=channels, bias=False
            )
            self.expand = torch.nn.Conv1d(channels, 2 * channels, kernel_size=1, bias=True)
            self.contract = torch.nn.Conv1d(2 * channels, channels, kernel_size=1, bias=True)
            self.norm = ChannelRMSNorm(channels)

        def forward(self, value):
            residual = value
            value = self.depthwise(value)
            value = self.expand(value)
            value = functional.gelu(value)
            value = self.contract(value)
            return self.norm(residual + value)

    class CosineClassifier(torch.nn.Module):
        def __init__(self, features: int, classes: int = 2, initial_scale: float = 10.0):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(classes, features))
            self.log_scale = torch.nn.Parameter(torch.tensor(math.log(initial_scale)))
            torch.nn.init.orthogonal_(self.weight)

        def forward(self, value):
            value = functional.normalize(value, dim=1, eps=1e-8)
            weight = functional.normalize(self.weight, dim=1, eps=1e-8)
            return functional.linear(value, weight) * self.log_scale.exp().clamp(max=100.0)

    class HETRModel(torch.nn.Module):
        transfer_parameter_count = 0
        feature_tokens = temporal_tokens
        transport_channels = 2 * n_transport_half_channels
        context_channels = n_context_channels
        feature_channels = transport_channels + context_channels

        def __init__(self):
            super().__init__()
            self.encoder_variant = encoder_variant
            self.feature_channels = int(type(self).feature_channels)
            self.feature_tokens = int(type(self).feature_tokens)
            self.transport_channels = int(type(self).transport_channels)
            self.context_channels = int(type(self).context_channels)
            self.transport_half_channels = n_transport_half_channels
            self.filter_bank = ConstrainedAnalyticFilterBank.build(float(sfreq), n_bands=n_bands)
            self.register_buffer(
                "left_indices", torch.as_tensor(left_indices, dtype=torch.long), persistent=False
            )
            self.register_buffer(
                "right_indices", torch.as_tensor(right_indices, dtype=torch.long), persistent=False
            )
            self.register_buffer(
                "midline_indices", torch.as_tensor(midline_indices, dtype=torch.long), persistent=False
            )
            self.pair_weights = torch.nn.Parameter(
                torch.empty(n_bands, spatial_projections, len(left_indices))
            )
            self.midline_weights = torch.nn.Parameter(
                torch.empty(n_bands, spatial_projections, len(midline_indices))
            )
            self.raw_midline_gain = torch.nn.Parameter(torch.tensor(_inverse_softplus(0.5)))
            self.lateral_block = StreamBlock(stream_channels)
            self.common_block = StreamBlock(stream_channels)
            self.lateral_projection = torch.nn.Linear(stream_channels, n_transport_half_channels)
            self.context_projection = torch.nn.Linear(stream_channels, n_context_channels)
            self.lateral_latent_norm = ChannelRMSNorm(n_transport_half_channels)
            self.context_latent_norm = ChannelRMSNorm(n_context_channels)
            self.raw_temporal_center_gaps = torch.nn.Parameter(
                _ordered_parameter_initialization(HETR_INITIAL_TEMPORAL_CENTERS, 0.0, 1.0)
            )
            initial_widths = (0.11, 0.15, 0.20, 0.13)
            width_fractions = [(value - 0.05) / (0.35 - 0.05) for value in initial_widths]
            self.raw_temporal_widths = torch.nn.Parameter(
                torch.tensor(
                    [math.log(value / (1.0 - value)) for value in width_fractions],
                    dtype=torch.float32,
                )
            )
            self.classifier = CosineClassifier(self.feature_channels * temporal_tokens)
            self.reset_parameters()

        def reset_parameters(self) -> None:
            torch.nn.init.xavier_uniform_(self.pair_weights)
            torch.nn.init.xavier_uniform_(self.midline_weights)
            torch.nn.init.orthogonal_(self.lateral_projection.weight)
            torch.nn.init.zeros_(self.lateral_projection.bias)
            torch.nn.init.orthogonal_(self.context_projection.weight)
            torch.nn.init.zeros_(self.context_projection.bias)

        @staticmethod
        def _row_normalize(weights):
            return weights / weights.square().sum(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()

        def band_centers_hz(self):
            return self.filter_bank.band_centers_hz()

        def bandwidths_hz(self):
            return self.filter_bank.bandwidths_hz()

        def temporal_centers(self):
            gaps = functional.softplus(self.raw_temporal_center_gaps) + 1e-4
            return torch.cumsum(gaps, dim=0)[:-1] / gaps.sum()

        def temporal_widths(self):
            return 0.05 + (0.35 - 0.05) * torch.sigmoid(self.raw_temporal_widths)

        def temporal_basis_weights(self, length: int, *, device=None, dtype=None):
            if int(length) < 2:
                raise ValueError("HETR temporal basis requires at least two samples")
            centers = self.temporal_centers().to(device=device, dtype=dtype)
            widths = self.temporal_widths().to(device=device, dtype=dtype)
            time = torch.linspace(0.0, 1.0, int(length), device=device, dtype=dtype)
            logits = -0.5 * ((time[None] - centers[:, None]) / widths[:, None]).square()
            weights = torch.softmax(logits, dim=1).clamp_min(1e-8)
            return weights / weights.sum(dim=1, keepdim=True)

        def spatial_components(self, x):
            analytic = self.filter_bank(x)
            left = analytic.index_select(2, self.left_indices)
            right = analytic.index_select(2, self.right_indices)
            midline = analytic.index_select(2, self.midline_indices)
            pair_weights = self._row_normalize(self.pair_weights)
            midline_weights = self._row_normalize(self.midline_weights)
            left = torch.einsum("bfjt,fpj->bfpt", left, pair_weights)
            right = torch.einsum("bfjt,fpj->bfpt", right, pair_weights)
            midline = torch.einsum("bfjt,fpj->bfpt", midline, midline_weights)
            common = 0.5 * (left + right) + functional.softplus(self.raw_midline_gain) * midline
            shape = (x.shape[0], stream_channels, analytic.shape[-1])
            return left.reshape(shape), right.reshape(shape), common.reshape(shape)

        def _soft_temporal_pool(self, value):
            basis = self.temporal_basis_weights(
                value.shape[-1], device=value.device, dtype=value.dtype
            )
            return torch.einsum("bct,kt->bck", value, basis)

        @staticmethod
        def _project_tokens(value, projection):
            return projection(value.transpose(1, 2)).transpose(1, 2)

        def forward_streams(self, x):
            if x.ndim != 3 or tuple(x.shape[1:]) != (n_chans, n_times):
                raise ValueError(f"HETR expected [batch, {n_chans}, {n_times}], got {tuple(x.shape)}")
            left, right, common = self.spatial_components(x)
            left = self._soft_temporal_pool(self.lateral_block(left))
            right = self._soft_temporal_pool(self.lateral_block(right))
            common = self._soft_temporal_pool(self.common_block(common))
            left = self._project_tokens(left, self.lateral_projection)
            right = self._project_tokens(right, self.lateral_projection)
            context = self._project_tokens(common, self.context_projection)
            left = self.lateral_latent_norm(left)
            right = self.lateral_latent_norm(right)
            context = self.context_latent_norm(context)
            return torch.cat((left, right), dim=1), context

        def forward_features(self, x):
            transport, context = self.forward_streams(x)
            return torch.cat((transport, context), dim=1)

        def transport_features(self, features):
            self._validate_features(features)
            return features[:, : self.transport_channels]

        def context_features(self, features):
            self._validate_features(features)
            return features[:, self.transport_channels :]

        def replace_transport_features(self, features, transported):
            self._validate_features(features)
            if transported.shape != features[:, : self.transport_channels].shape:
                raise ValueError(
                    f"Transported HETR stream has shape {tuple(transported.shape)}, expected "
                    f"{tuple(features[:, : self.transport_channels].shape)}"
                )
            return torch.cat((transported, features[:, self.transport_channels :]), dim=1)

        def reflect_transport_features(self, transport):
            if transport.ndim != 3 or transport.shape[1] != self.transport_channels:
                raise ValueError(
                    f"HETR transport reflection expected [batch, {self.transport_channels}, "
                    f"{self.feature_tokens}], got {tuple(transport.shape)}"
                )
            half = self.transport_half_channels
            return torch.cat((transport[:, half:], transport[:, :half]), dim=1)

        def _validate_features(self, features) -> None:
            if features.ndim != 3 or tuple(features.shape[1:]) != (
                self.feature_channels,
                self.feature_tokens,
            ):
                raise ValueError(
                    f"HETR classifier expected [batch, {self.feature_channels}, "
                    f"{self.feature_tokens}], got {tuple(features.shape)}"
                )

        def classify_features(self, features):
            self._validate_features(features)
            return self.classifier(features.reshape(features.shape[0], -1))

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

        def orthogonality_loss(self, features):
            transport = self.transport_features(features).permute(0, 2, 1).reshape(
                -1, self.transport_channels
            )
            context = self.context_features(features).permute(0, 2, 1).reshape(
                -1, self.context_channels
            )
            transport = transport - transport.mean(dim=0, keepdim=True)
            context = context - context.mean(dim=0, keepdim=True)
            transport = transport / transport.square().sum(dim=0, keepdim=True).clamp_min(1e-8).sqrt()
            context = context / context.square().sum(dim=0, keepdim=True).clamp_min(1e-8).sqrt()
            return (transport.transpose(0, 1) @ context).square().mean()

        def equivariance_loss(self, features, reflected_features):
            expected_transport = self.reflect_transport_features(self.transport_features(features))
            observed_transport = self.transport_features(reflected_features)
            expected_context = self.context_features(features)
            observed_context = self.context_features(reflected_features)
            transport_scale = expected_transport.detach().square().mean().clamp_min(1e-6)
            context_scale = expected_context.detach().square().mean().clamp_min(1e-6)
            return 0.5 * (
                functional.mse_loss(observed_transport, expected_transport) / transport_scale
                + functional.mse_loss(observed_context, expected_context) / context_scale
            )

        def training_loss(self, x, labels, criterion, auxiliary_config: dict[str, Any] | None = None):
            config = auxiliary_config or {}
            mirror_ce_weight = float(config.get("mirror_classification_weight", 1.0))
            equivariance_weight = float(config.get("equivariance_weight", 0.1))
            orthogonality_weight = float(config.get("orthogonality_weight", 0.01))
            if min(mirror_ce_weight, equivariance_weight, orthogonality_weight) < 0:
                raise ValueError("HETR auxiliary loss weights must be non-negative")
            features = self.forward_features(x)
            logits = self.classify_features(features)
            original_ce = criterion(logits, labels)
            reflected_features = self.forward_features(reflect_eeg(x))
            reflected_logits = self.classify_features(reflected_features)
            reflected_ce = criterion(reflected_logits, 1 - labels)
            classification = (
                original_ce + mirror_ce_weight * reflected_ce
            ) / (1.0 + mirror_ce_weight)
            equivariance = self.equivariance_loss(features, reflected_features)
            orthogonality = 0.5 * (
                self.orthogonality_loss(features) + self.orthogonality_loss(reflected_features)
            )
            total = (
                classification
                + equivariance_weight * equivariance
                + orthogonality_weight * orthogonality
            )
            components = {
                "classification": classification.detach(),
                "original_ce": original_ce.detach(),
                "reflected_ce": reflected_ce.detach(),
                "equivariance": equivariance.detach(),
                "orthogonality": orthogonality.detach(),
            }
            return total, logits, components

    return HETRModel()


def hetr_architecture_metadata() -> dict[str, object]:
    return {
        "representation": "hemispheric_equivariant_transport_ready_encoder",
        "analytic_filter_bank": "ordered_learnable_quadrature_gabor",
        "band_range_hz": list(HETR_BAND_RANGE_HZ),
        "initial_band_centers_hz": list(HETR_INITIAL_CENTERS_HZ),
        "initial_bandwidths_hz": list(HETR_INITIAL_BANDWIDTHS_HZ),
        "left_right_pairs": [list(value) for value in EEGMMIDB_LEFT_RIGHT_PAIRS],
        "midline_channels": list(EEGMMIDB_MIDLINE),
        "spatial_projections_per_band": 4,
        "temporal_basis_roles": list(HETR_TEMPORAL_ROLES),
        "temporal_tokens": 4,
        "transport_channels": 24,
        "context_channels": 8,
        "normalization": "RMSNorm_without_trial_batch_statistics",
        "classifier": "cosine_classifier",
        "mirror_objective": True,
        "cross_stream_orthogonality": True,
        "external_pretraining": False,
    }
