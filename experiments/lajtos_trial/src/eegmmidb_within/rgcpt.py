from __future__ import annotations

import copy
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .deep import ChannelStandardizer, _device
from .hesd import HESD_VARIANTS, build_hesd_model, hesd_architecture_metadata
from .hetr import HETR_VARIANTS, build_hetr_model, hetr_architecture_metadata
from .randomness import seed_everything
from .safer import SAFER_VARIANTS, build_safer_model, safer_architecture_metadata


SST_VARIANTS = (
    "sst",
    "sst_single_kernel",
    "sst_no_spatial",
    "sst_whole_pool",
    "sst_drop_21",
    "sst_drop_31",
    "sst_drop_41",
    "sst_drop_61",
)
TRANSFER_ENCODERS = SST_VARIANTS + HESD_VARIANTS + HETR_VARIANTS + SAFER_VARIANTS + (
    "eegnet_feature",
    "eegnet_feature_matched",
    "eegnet_feature_k36",
    "eegnet_feature_mirror",
    "eegnet_feature_hetr_matched",
    "eegnet_exact",
    "eegconformer",
    "msvtnet",
    # These aliases are deliberately separate from the ordinary deep baseline
    # names.  They expose the *same* official Deep4Net/LMDA-Net computation
    # graphs at a [B,C,T] feature boundary for SACRE-Cal, without changing the
    # pre-existing DeepConvNet baseline code path.
    "deepconvnet_sacre",
    "lmda_net_sacre",
)


def _tensor_sha256(value) -> str:
    array = value.detach().cpu().numpy().astype("<f4", copy=False)
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _freeze_batch_norm_running_stats(model) -> None:
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


class _SSTBranch:
    """Namespace used only to keep the branch construction readable."""

    @staticmethod
    def build(kernel_length: int, spatial_channels: int, learn_spatial: bool = True):
        import torch

        class MeanChannels(torch.nn.Module):
            def forward(self, value):
                return value.mean(dim=2, keepdim=True)

        spatial_layers = (
            [
                (
                    "spatial",
                    torch.nn.Conv2d(
                        4,
                        8,
                        kernel_size=(spatial_channels, 1),
                        groups=4,
                        bias=False,
                    ),
                )
            ]
            if learn_spatial
            else [
                ("spatial_mean", MeanChannels()),
                ("spatial_mix", torch.nn.Conv2d(4, 8, kernel_size=(1, 1), bias=False)),
            ]
        )
        return torch.nn.Sequential(
            OrderedDict(
                [
                    (
                        "temporal",
                        torch.nn.Conv2d(
                            1,
                            4,
                            kernel_size=(1, kernel_length),
                            stride=(1, 2),
                            padding=(0, kernel_length // 2),
                            bias=False,
                        ),
                    ),
                    *spatial_layers,
                    ("batch_norm", torch.nn.BatchNorm2d(8)),
                    ("elu", torch.nn.ELU()),
                ]
            )
        )


def _segment_pool(features, segments: int = 4):
    import torch

    if features.ndim != 3 or features.shape[-1] != 20:
        raise ValueError(f"Expected feature map [batch, channels, 20], got {tuple(features.shape)}")
    if segments == 1:
        return features.mean(dim=-1)
    if segments != 4:
        raise ValueError("SST classifier segments must be 1 or 4")
    return torch.cat([features[..., start : start + 5].mean(dim=-1) for start in (0, 5, 10, 15)], dim=1)


def _build_sst_model(
    n_chans: int,
    n_times: int,
    kernels: tuple[int, ...] = (21, 31, 41, 61),
    learn_spatial: bool = True,
    classifier_segments: int = 4,
    encoder_variant: str = "sst",
):
    import torch

    if n_chans != 64:
        # Small-channel synthetic tests retain the same grouped-spatial construction.
        spatial_channels = int(n_chans)
    else:
        spatial_channels = 64

    class SSTModel(torch.nn.Module):
        encoder_variant = ""
        feature_channels = 0
        feature_tokens = 20
        transfer_parameter_count = 0

        def __init__(self):
            super().__init__()
            self.encoder_variant = encoder_variant
            self.feature_channels = 8 * len(kernels)
            self.classifier_segments = int(classifier_segments)
            self.branches = torch.nn.ModuleList()
            for kernel_length in kernels:
                self.branches.append(
                    _SSTBranch.build(kernel_length, spatial_channels, learn_spatial=learn_spatial)
                )
            self.temporal_pool = torch.nn.AvgPool2d(kernel_size=(1, 16), stride=(1, 16))
            self.dropout = torch.nn.Dropout(p=0.25)
            self.classifier = torch.nn.Linear(
                self.classifier_segments * self.feature_channels,
                2,
            )

        def forward_features(self, x):
            if x.ndim != 3 or x.shape[1] != spatial_channels or x.shape[2] != n_times:
                raise ValueError(
                    f"SST expected [batch, {spatial_channels}, {n_times}], got {tuple(x.shape)}"
                )
            values = x.unsqueeze(1)
            values = torch.cat([branch(values) for branch in self.branches], dim=1)
            values = self.temporal_pool(values).squeeze(2)
            if values.shape[-1] != 20:
                values = torch.nn.functional.adaptive_avg_pool1d(values, 20)
            return values

        def classify_features(self, features):
            return self.classifier(
                _segment_pool(self.dropout(features), segments=self.classifier_segments)
            )

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return SSTModel()


def _build_eegnet_feature_model(
    n_chans: int,
    n_times: int,
    sfreq: float,
    feature_channels: int = 16,
    temporal_filters: int = 8,
    depth_multiplier: int = 2,
    encoder_variant: str = "eegnet_feature",
):
    import torch

    try:
        from braindecode.models import EEGNetv4
    except ImportError as error:
        raise RuntimeError("Braindecode 0.8 is required for the EEGNet feature control") from error

    base = EEGNetv4(
        n_chans=n_chans,
        n_outputs=2,
        n_times=n_times,
        final_conv_length="auto",
        F1=temporal_filters,
        D=depth_multiplier,
        F2=feature_channels,
        kernel_length=int(round(sfreq / 2.5)),
        drop_prob=0.25,
    )

    class EEGNetFeatureModel(torch.nn.Module):
        encoder_variant = ""
        feature_channels = 0
        feature_tokens = 20
        transfer_parameter_count = 0

        def __init__(self):
            super().__init__()
            self.encoder_variant = encoder_variant
            self.feature_channels = int(feature_channels)
            self.temporal_filters = int(temporal_filters)
            self.depth_multiplier = int(depth_multiplier)
            self.encoder = torch.nn.Sequential(
                OrderedDict((name, module) for name, module in base.named_children() if name != "final_layer")
            )
            self.classifier = torch.nn.Linear(4 * self.feature_channels, 2)

        def forward_features(self, x):
            values = self.encoder(x)
            if values.ndim != 4 or values.shape[2] != 1:
                raise RuntimeError(f"Unexpected EEGNet feature shape {tuple(values.shape)}")
            values = values.squeeze(2)
            return torch.nn.functional.adaptive_avg_pool1d(values, 20)

        def classify_features(self, features):
            return self.classifier(_segment_pool(features))

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return EEGNetFeatureModel()


def _build_eegnet_exact_model(n_chans: int, n_times: int, sfreq: float):
    """Expose the exact EEGNetv4 feature map without changing its classifier.

    The ordinary ``eegnet_feature`` control intentionally replaces Braindecode's
    final convolution with segment pooling and a linear head.  That is useful for
    representation experiments, but it is not an exact EEGNet comparison.  This
    wrapper keeps every original child module, including ``final_layer``, so its
    state dict and logits are identical to ``build_model('eegnet')``.  RGCPT sees
    the pre-classifier map as [B, C, T] and the original final layer still
    produces the logits.
    """
    import torch

    try:
        from braindecode.models import EEGNetv4
    except ImportError as error:
        raise RuntimeError("Braindecode 0.8 is required for exact EEGNet RGCPT") from error

    base = EEGNetv4(
        n_chans=n_chans,
        n_outputs=2,
        n_times=n_times,
        final_conv_length="auto",
        F1=8,
        D=2,
        F2=16,
        kernel_length=int(round(sfreq / 2.5)),
        drop_prob=0.25,
    )

    class ExactEEGNetRGCPT(torch.nn.Module):
        encoder_variant = "eegnet_exact"
        feature_channels = 16
        feature_tokens = 20
        temporal_filters = 8
        depth_multiplier = 2
        transfer_parameter_count = 0

        def __init__(self):
            super().__init__()
            for name, module in base.named_children():
                self.add_module(name, module)

        def forward_features(self, x):
            value = x
            for name, module in self.named_children():
                if name == "final_layer":
                    break
                value = module(value)
            if value.ndim != 4 or value.shape[1:] != (16, 1, 20):
                raise RuntimeError(
                    f"Unexpected exact EEGNet feature shape {tuple(value.shape)}"
                )
            return value.squeeze(2)

        def classify_features(self, features):
            if features.ndim != 3 or features.shape[1:] != (16, 20):
                raise ValueError(
                    f"Expected exact EEGNet RGCPT features [batch, 16, 20], got {tuple(features.shape)}"
                )
            logits = self.final_layer(features.unsqueeze(2))
            if logits.ndim > 2:
                logits = logits.squeeze()
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            return logits

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return ExactEEGNetRGCPT()


def _build_eegconformer_model(n_chans: int, n_times: int, sfreq: float):
    """Complete Braindecode 0.8 EEG-Conformer with an RGCPT boundary.

    The published patch embedding, six transformer blocks, fully connected
    head, and final classifier are retained. RGCPT transports the sequence
    emitted by the transformer; no layer is removed or replaced.
    """
    import torch

    try:
        from braindecode.models import EEGConformer as OfficialEEGConformer
    except ImportError as error:
        raise RuntimeError(
            "Braindecode 0.8.1 with EEGConformer is required for EEG-Conformer RGCPT"
        ) from error

    import importlib.metadata

    if importlib.metadata.version("braindecode") != "0.8.1":
        raise RuntimeError("This frozen within-subject bundle requires braindecode==0.8.1")

    kwargs = {
        "n_chans": n_chans,
        "n_outputs": 2,
        "n_times": n_times,
        "sfreq": sfreq,
        "n_filters_time": 40,
        "filter_time_length": 25,
        "pool_time_length": 75,
        "pool_time_stride": 15,
        "drop_prob": 0.5,
        "att_drop_prob": 0.5,
        "final_fc_length": "auto",
        "return_features": False,
        "add_log_softmax": False,
        "att_depth": 6,
        "att_heads": 10,
    }
    network = OfficialEEGConformer(**kwargs)

    class EEGConformerRGCPT(torch.nn.Module):
        encoder_variant = "eegconformer"
        feature_channels = 40
        transfer_parameter_count = 0

        def __init__(self):
            super().__init__()
            self.network = network
            # Read geometry without an extra training-mode forward that would
            # mutate BatchNorm buffers and consume the dropout RNG stream.
            self.feature_tokens = (n_times - 25 + 1 - 75) // 15 + 1

        def forward_features(self, x):
            value = x
            if value.ndim != 3:
                raise ValueError(
                    f"EEGConformer expects [batch, channels, time], got {tuple(value.shape)}"
                )
            value = self.network.patch_embedding(value.unsqueeze(1))
            return self.network.transformer(value).transpose(1, 2)

        def forward_features_with_aux(self, x):
            """Return the representation and logits from one complete forward pass.

            The additional method is used by the backbone DANN control.  It does
            not alter the EEG-Conformer graph; it only avoids evaluating the
            dropout-bearing transformer twice when the domain discriminator and
            the original classifier consume the same representation.
            """
            features = self.forward_features(x)
            return features, self.classify_features(features), []

        def classify_features(self, features):
            if features.ndim != 3 or features.shape[1:] != (self.feature_channels, self.feature_tokens):
                raise ValueError(
                    "EEGConformer RGCPT features must be [batch,40,tokens], "
                    f"got {tuple(features.shape)}"
                )
            return self.network.final_layer(self.network.fc(features.transpose(1, 2)))

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return EEGConformerRGCPT()


def _build_msvtnet_model(n_chans: int, n_times: int, sfreq: float):
    """Complete published MSVTNet with its four auxiliary branch heads."""
    import torch
    import torch.nn.functional as F

    del sfreq
    try:
        from .msvtnet import MSVTNet as OfficialMSVTNet
    except ImportError as error:
        raise RuntimeError("The bundled complete MSVTNet implementation is missing") from error

    network = OfficialMSVTNet(
        n_chans=n_chans,
        n_outputs=2,
        n_times=n_times,
        n_filters_list=(9, 9, 9, 9),
        conv1_kernels_size=(15, 31, 63, 125),
        conv2_kernel_size=15,
        depth_multiplier=2,
        pool1_size=8,
        pool2_size=7,
        drop_prob=0.3,
        num_heads=8,
        ffn_expansion_factor=1,
        att_drop_prob=0.5,
        num_layers=2,
        return_features=False,
    )

    class MSVTNetRGCPT(torch.nn.Module):
        encoder_variant = "msvtnet"
        feature_channels = 72
        feature_tokens = 1
        transfer_parameter_count = 0

        def __init__(self):
            super().__init__()
            self.network = network

        def _branch_features(self, x):
            value = self.network.ensure_dim(x)
            return [tsconv(value) for tsconv in self.network.mstsconv]

        def _forward_components(self, x):
            branch_features = self._branch_features(x)
            branch_logits = [
                branch(branch_features[index])
                for index, branch in enumerate(self.network.branch_head)
            ]
            stacked = torch.stack(branch_features, dim=2)
            stacked = stacked.view(stacked.size(0), stacked.size(1), -1)
            transformed = self.network.transformer(stacked)
            features = transformed.unsqueeze(-1)
            return features, self.network.final_layer(transformed), branch_logits

        def forward_with_aux(self, x):
            _, final_logits, branch_logits = self._forward_components(x)
            return final_logits, branch_logits

        def forward_features_with_aux(self, x):
            return self._forward_components(x)

        def forward_features(self, x):
            branch_features = self._branch_features(x)
            stacked = torch.stack(branch_features, dim=2)
            stacked = stacked.view(stacked.size(0), stacked.size(1), -1)
            # Preserve the class-token representation, exposing [B,C,T] to
            # the unchanged RGCPT implementation. No pooling or projection.
            return self.network.transformer(stacked).unsqueeze(-1)

        def classify_features(self, features):
            if features.ndim != 3 or features.shape[1:] != (self.feature_channels, 1):
                raise ValueError(
                    "MSVTNet RGCPT features must be [batch,72,1], "
                    f"got {tuple(features.shape)}"
                )
            return self.network.final_layer(features[:, :, 0])

        def training_loss(self, x, y, criterion, auxiliary_config=None):
            del auxiliary_config
            final_logits, branch_logits = self.forward_with_aux(x)
            end_loss = criterion(final_logits, y)
            branch_loss = torch.stack([criterion(value, y) for value in branch_logits]).sum()
            lam = 0.6
            return lam * end_loss + (1.0 - lam) * branch_loss, final_logits, branch_logits

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return MSVTNetRGCPT()


def _build_deepconvnet_model(n_chans: int, n_times: int, sfreq: float):
    """Official Braindecode 1.5 Deep4Net with a pre-classifier boundary.

    The network is not simplified: all official Deep4Net layers remain in the
    graph.  The only change is that the final ``[200, 3, 1]`` feature map is
    exposed as ``[200, 3]`` for the channel-wise SACRE-Cal classifier; the
    original final convolution is retained by ``classify_features``.
    """
    import importlib.metadata
    import torch

    try:
        from braindecode.models import Deep4Net as OfficialDeep4Net
    except Exception as error:
        raise RuntimeError(
            "Braindecode 1.5.0 with Deep4Net is required for DeepConvNet SACRE-Cal"
        ) from error
    if importlib.metadata.version("braindecode") != "1.5.0":
        raise RuntimeError(
            "DeepConvNet SACRE-Cal requires braindecode==1.5.0"
        )

    del sfreq
    network = OfficialDeep4Net(
        n_chans=n_chans,
        n_outputs=2,
        n_times=n_times,
        final_conv_length="auto",
    )

    class DeepConvNetRGCPT(torch.nn.Module):
        encoder_variant = "deepconvnet_sacre"
        feature_channels = 200
        feature_tokens = 3
        transfer_parameter_count = 0

        def __init__(self):
            super().__init__()
            self.network = network

        def _pre_final(self, x):
            value = x
            for name, module in self.network.named_children():
                if name == "final_layer":
                    break
                value = module(value)
            return value

        def forward_features(self, x):
            value = self._pre_final(x)
            if value.ndim != 4 or value.shape[2:] != (self.feature_tokens, 1):
                raise RuntimeError(
                    "Deep4Net SACRE-Cal feature map must be [batch,200,3,1], "
                    f"got {tuple(value.shape)}"
                )
            return value.squeeze(-1)

        def classify_features(self, features):
            if features.ndim != 3 or features.shape[1:] != (
                self.feature_channels,
                self.feature_tokens,
            ):
                raise ValueError(
                    "Deep4Net SACRE-Cal features must be [batch,200,3], "
                    f"got {tuple(features.shape)}"
                )
            return self.network.final_layer(features.unsqueeze(-1))

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return DeepConvNetRGCPT()


def _build_lmda_net_model(n_chans: int, n_times: int, sfreq: float):
    """Author-faithful LMDA-Net with its final feature tensor exposed.

    This is the LMDA implementation used by the existing MI-only bundle.  Its
    final pre-classifier tensor is ``[B, 9, 1, 35]``; SACRE-Cal receives the
    exact tensor reshaped to ``[B, 9, 35]`` and the unchanged linear classifier
    is used by the ordinary forward path.
    """
    import torch

    del sfreq

    class EEGDepthAttention(torch.nn.Module):
        def __init__(self, width: int, channels: int, kernel_size: int = 7):
            super().__init__()
            self.channels = int(channels)
            self.adaptive_pool = torch.nn.AdaptiveAvgPool2d((1, int(width)))
            self.conv = torch.nn.Conv2d(
                1,
                1,
                kernel_size=(int(kernel_size), 1),
                padding=(int(kernel_size) // 2, 0),
                bias=True,
            )
            self.softmax = torch.nn.Softmax(dim=-2)

        def forward(self, x):
            x_pool = self.adaptive_pool(x)
            x_transpose = x_pool.transpose(-2, -3)
            weights = self.softmax(self.conv(x_transpose)).transpose(-2, -3)
            return weights * self.channels * x

    class LMDAFeatureModel(torch.nn.Module):
        encoder_variant = "lmda_net_sacre"
        feature_channels = 9
        feature_tokens = 35
        transfer_parameter_count = 0

        def __init__(self):
            super().__init__()
            depth = 9
            kernel = 75
            channel_depth1 = 24
            channel_depth2 = 9
            avepool = 16
            self.n_chans = int(n_chans)
            self.n_times = int(n_times)
            self.channel_weight = torch.nn.Parameter(
                torch.randn(depth, 1, self.n_chans)
            )
            torch.nn.init.xavier_uniform_(self.channel_weight.data)
            self.time_conv = torch.nn.Sequential(
                torch.nn.Conv2d(depth, channel_depth1, kernel_size=(1, 1), bias=False),
                torch.nn.BatchNorm2d(channel_depth1),
                torch.nn.Conv2d(
                    channel_depth1,
                    channel_depth1,
                    kernel_size=(1, kernel),
                    groups=channel_depth1,
                    bias=False,
                ),
                torch.nn.BatchNorm2d(channel_depth1),
                torch.nn.GELU(),
            )
            self.chanel_conv = torch.nn.Sequential(
                torch.nn.Conv2d(channel_depth1, channel_depth2, kernel_size=(1, 1), bias=False),
                torch.nn.BatchNorm2d(channel_depth2),
                torch.nn.Conv2d(
                    channel_depth2,
                    channel_depth2,
                    kernel_size=(self.n_chans, 1),
                    groups=channel_depth2,
                    bias=False,
                ),
                torch.nn.BatchNorm2d(channel_depth2),
                torch.nn.GELU(),
            )
            temporal_width = self.n_times - kernel + 1
            if temporal_width < 1:
                raise ValueError("LMDA temporal kernel is longer than input window")
            self.depth_attention = EEGDepthAttention(
                temporal_width, channel_depth1, kernel_size=7
            )
            self.norm = torch.nn.Sequential(
                torch.nn.AvgPool3d(kernel_size=(1, 1, avepool)),
                torch.nn.Dropout(p=0.65),
            )
            # Preserve the author implementation's inferred classifier width.
            with torch.no_grad():
                value = torch.ones((1, 1, self.n_chans, self.n_times))
                value = torch.einsum(
                    "bdcw,hdc->bhcw", value, self.channel_weight
                )
                value = self.depth_attention(self.time_conv(value))
                value = self.norm(self.chanel_conv(value))
                feature_dim = int(value.flatten(1).shape[1])
                self.feature_channels = int(value.shape[1])
                self.feature_tokens = int(value.shape[-1])
            self.classifier = torch.nn.Linear(feature_dim, 2)
            for module in self.modules():
                if isinstance(module, torch.nn.Conv2d):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)
                elif isinstance(module, torch.nn.BatchNorm2d):
                    torch.nn.init.ones_(module.weight)
                    torch.nn.init.zeros_(module.bias)
                elif isinstance(module, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)

        def _feature_map(self, x):
            if x.ndim != 3:
                raise ValueError(
                    f"LMDA-Net expects [batch, channels, time], got {tuple(x.shape)}"
                )
            value = x.unsqueeze(1)
            value = torch.einsum("bdcw,hdc->bhcw", value, self.channel_weight)
            value = self.time_conv(value)
            value = self.depth_attention(value)
            value = self.chanel_conv(value)
            return self.norm(value)

        def forward_features(self, x):
            value = self._feature_map(x)
            if value.ndim != 4 or value.shape[2] != 1:
                raise RuntimeError(
                    "LMDA-Net SACRE-Cal feature map must be [batch,9,1,T], "
                    f"got {tuple(value.shape)}"
                )
            return value.squeeze(2)

        def classify_features(self, features):
            if features.ndim != 3 or features.shape[1] != self.feature_channels:
                raise ValueError(
                    "LMDA-Net SACRE-Cal features must be [batch,9,T], "
                    f"got {tuple(features.shape)}"
                )
            return self.classifier(features.flatten(1))

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return LMDAFeatureModel()


def build_transfer_model(encoder_variant: str, n_chans: int, n_times: int, sfreq: float):
    if encoder_variant in SAFER_VARIANTS:
        return build_safer_model(
            n_chans=n_chans,
            n_times=n_times,
            sfreq=sfreq,
            encoder_variant=encoder_variant,
        )
    if encoder_variant in HETR_VARIANTS:
        return build_hetr_model(
            n_chans=n_chans,
            n_times=n_times,
            sfreq=sfreq,
            encoder_variant=encoder_variant,
        )
    if encoder_variant in HESD_VARIANTS:
        return build_hesd_model(
            n_chans=n_chans,
            n_times=n_times,
            sfreq=sfreq,
            encoder_variant=encoder_variant,
        )
    if encoder_variant == "sst":
        return _build_sst_model(n_chans, n_times)
    if encoder_variant == "sst_single_kernel":
        return _build_sst_model(
            n_chans,
            n_times,
            kernels=(41, 41, 41, 41),
            encoder_variant=encoder_variant,
        )
    if encoder_variant == "sst_no_spatial":
        return _build_sst_model(
            n_chans,
            n_times,
            learn_spatial=False,
            encoder_variant=encoder_variant,
        )
    if encoder_variant == "sst_whole_pool":
        return _build_sst_model(
            n_chans,
            n_times,
            classifier_segments=1,
            encoder_variant=encoder_variant,
        )
    drop_kernels = {
        "sst_drop_21": (31, 41, 61),
        "sst_drop_31": (21, 41, 61),
        "sst_drop_41": (21, 31, 61),
        "sst_drop_61": (21, 31, 41),
    }
    if encoder_variant in drop_kernels:
        return _build_sst_model(
            n_chans,
            n_times,
            kernels=drop_kernels[encoder_variant],
            encoder_variant=encoder_variant,
        )
    if encoder_variant == "eegnet_feature":
        return _build_eegnet_feature_model(n_chans, n_times, sfreq)
    if encoder_variant == "eegnet_feature_matched":
        return _build_eegnet_feature_model(
            n_chans,
            n_times,
            sfreq,
            feature_channels=44,
            encoder_variant="eegnet_feature_matched",
        )
    if encoder_variant == "eegnet_feature_k36":
        return _build_eegnet_feature_model(
            n_chans,
            n_times,
            sfreq,
            feature_channels=36,
            encoder_variant="eegnet_feature_k36",
        )
    if encoder_variant == "eegnet_feature_mirror":
        return _build_eegnet_feature_model(
            n_chans,
            n_times,
            sfreq,
            encoder_variant="eegnet_feature_mirror",
        )
    if encoder_variant == "eegnet_feature_hetr_matched":
        return _build_eegnet_feature_model(
            n_chans,
            n_times,
            sfreq,
            feature_channels=175,
            temporal_filters=16,
            depth_multiplier=2,
            encoder_variant="eegnet_feature_hetr_matched",
        )
    if encoder_variant == "eegnet_exact":
        return _build_eegnet_exact_model(n_chans, n_times, sfreq)
    if encoder_variant == "eegconformer":
        return _build_eegconformer_model(n_chans, n_times, sfreq)
    if encoder_variant == "msvtnet":
        return _build_msvtnet_model(n_chans, n_times, sfreq)
    if encoder_variant == "deepconvnet_sacre":
        return _build_deepconvnet_model(n_chans, n_times, sfreq)
    if encoder_variant == "lmda_net_sacre":
        return _build_lmda_net_model(n_chans, n_times, sfreq)
    raise ValueError(f"Unknown transfer encoder {encoder_variant!r}")


def transfer_architecture_metadata(
    encoder_variant: str,
    n_chans: int,
    n_times: int,
    sfreq: float,
) -> dict[str, Any]:
    import torch

    model = build_transfer_model(encoder_variant, n_chans, n_times, sfreq)
    metadata = {
        "method": encoder_variant,
        "encoder_variant": encoder_variant,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "trainable_parameter_count": int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
        "transfer_parameter_count": 0,
        "feature_channels": int(model.feature_channels),
        "feature_tokens": int(model.feature_tokens),
        "n_chans": int(n_chans),
        "n_times": int(n_times),
        "sfreq": float(sfreq),
        "torch_version": torch.__version__,
    }
    if encoder_variant in HESD_VARIANTS:
        metadata.update(hesd_architecture_metadata(encoder_variant))
    if encoder_variant in HETR_VARIANTS:
        metadata.update(hetr_architecture_metadata())
    if encoder_variant in SAFER_VARIANTS:
        metadata.update(safer_architecture_metadata(encoder_variant))
    if encoder_variant.startswith("eegnet_feature"):
        metadata.update(
            {
                "eegnet_F1": int(model.temporal_filters),
                "eegnet_D": int(model.depth_multiplier),
                "eegnet_F2": int(model.feature_channels),
            }
        )
    elif encoder_variant == "eegnet_exact":
        metadata.update(
            {
                "eegnet_F1": 8,
                "eegnet_D": 2,
                "eegnet_F2": 16,
                "classifier_graph": "unchanged_braindecode_eegnetv4_final_layer",
                "feature_extraction_boundary": "pre_final_layer_feature_map",
            }
        )
    elif encoder_variant == "eegconformer":
        metadata.update(
            {
                "architecture_source": "Braindecode 0.8.1 EEGConformer / Song et al. 2022",
                "feature_extraction_boundary": "post_transformer_token_sequence_before_fc_head",
                "n_filters_time": 40,
                "filter_time_length": 25,
                "pool_time_length": 75,
                "pool_time_stride": 15,
                "att_depth": 6,
                "att_heads": 10,
                "representation_preserved": True,
            }
        )
    elif encoder_variant == "msvtnet":
        metadata.update(
            {
                "architecture_source": "Bundled complete Braindecode 1.5 MSVTNet port / Liu et al. 2024",
                "feature_extraction_boundary": "post_transformer_class_token_before_final_linear",
                "n_filters_list": [9, 9, 9, 9],
                "conv1_kernels_size": [15, 31, 63, 125],
                "conv2_kernel_size": 15,
                "depth_multiplier": 2,
                "pool1_size": 8,
                "pool2_size": 7,
                "num_heads": 8,
                "num_layers": 2,
                "joint_auxiliary_loss_lambda": 0.6,
                "representation_preserved": True,
            }
        )
    elif encoder_variant == "deepconvnet_sacre":
        metadata.update(
            {
                "architecture_source": "Braindecode 1.5.0 Deep4Net / Schirrmeister et al.",
                "feature_extraction_boundary": "pre_final_layer_feature_map_squeezed_singleton_spatial_axis",
                "feature_map_before_boundary": [200, 3, 1],
                "classifier_graph": "unchanged_braindecode_1.5.0_deep4net_final_layer",
                "representation_preserved": True,
            }
        )
    elif encoder_variant == "lmda_net_sacre":
        metadata.update(
            {
                "architecture_source": "Author LMDA-Net implementation (existing MI-only bundle)",
                "feature_extraction_boundary": "pre_classifier_feature_map_squeezed_singleton_spatial_axis",
                "feature_map_before_boundary": [9, 1, 35],
                "classifier_graph": "unchanged_author_lmda_linear_classifier",
                "representation_preserved": True,
            }
        )
    return metadata


def _domain_statistics(features, labels, epsilon: float) -> dict[str, Any]:
    import torch

    labels = labels.to(dtype=torch.long)
    means = []
    variances = []
    counts = []
    for label in (0, 1):
        selected = features[labels == label]
        count = int(selected.shape[0])
        counts.append(count)
        if count == 0:
            means.append(torch.zeros_like(features[0]))
            variances.append(torch.zeros_like(features[0]))
        else:
            means.append(selected.mean(dim=0))
            variances.append(selected.var(dim=0, unbiased=count > 1))
    return {
        "mean": torch.stack(means),
        "variance": torch.stack(variances).clamp_min(0.0),
        "count": torch.tensor(counts, dtype=torch.long, device=features.device),
        "epsilon": float(epsilon),
    }


def _paired_shrunk_statistics(source, source_labels, target, target_labels, epsilon: float):
    import torch

    source_raw = _domain_statistics(source, source_labels, epsilon)
    target_raw = _domain_statistics(target, target_labels, epsilon)
    variance_bar = torch.stack([source_raw["variance"], target_raw["variance"]]).mean(dim=(0, 1))

    def shrink(raw):
        count = raw["count"].to(dtype=source.dtype)
        alpha = 2.0 / (count + 2.0)
        variance = (
            (1.0 - alpha[:, None, None]) * raw["variance"]
            + alpha[:, None, None] * variance_bar[None]
            + float(epsilon)
        )
        return {
            "mean": raw["mean"].detach(),
            "variance": variance.detach(),
            "std": variance.sqrt().detach(),
            "count": raw["count"].detach(),
        }

    return shrink(source_raw), shrink(target_raw)


@dataclass(frozen=True)
class RGCPTStatistics:
    source_mean: Any
    target_mean: Any
    source_std: Any
    target_std: Any
    source_count: Any
    target_count: Any

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_mean": self.source_mean,
            "target_mean": self.target_mean,
            "source_std": self.source_std,
            "target_std": self.target_std,
            "source_count": self.source_count,
            "target_count": self.target_count,
        }


class RGCPTTransfer:
    def __init__(
        self,
        gate,
        pilot_source_mean,
        pilot_target_mean,
        tau_g: float,
        variance_epsilon: float,
        scale_bounds: tuple[float, float] = (0.5, 2.0),
        transport_components: str = "both",
    ) -> None:
        import torch

        if gate.ndim != 3 or gate.shape[0] != 2:
            raise ValueError(f"Gate must be [2, K, L], got {tuple(gate.shape)}")
        if transport_components not in {"both", "mean", "scale"}:
            raise ValueError("transport_components must be 'both', 'mean', or 'scale'")
        low, high = map(float, scale_bounds)
        if not 0 < low <= 1 <= high:
            raise ValueError("scale_bounds must satisfy 0 < low <= 1 <= high")
        self.gate = gate.detach().clamp(0.0, 1.0)
        self.r_class = self.gate.mean(dim=(1, 2)).detach()
        self.pilot_source_mean = pilot_source_mean.detach()
        self.pilot_target_mean = pilot_target_mean.detach()
        self.tau_g = float(tau_g)
        self.variance_epsilon = float(variance_epsilon)
        self.scale_bounds = (low, high)
        self.transport_components = transport_components
        self._torch = torch

    @classmethod
    def fit_pilot(
        cls,
        source_features,
        source_labels,
        target_features,
        target_labels,
        tau_g: float,
        variance_epsilon: float = 1e-5,
        scale_bounds: tuple[float, float] = (0.5, 2.0),
        transport_components: str = "both",
    ) -> "RGCPTTransfer":
        import torch

        if float(tau_g) <= 0:
            raise ValueError("tau_g must be positive")
        source, target = _paired_shrunk_statistics(
            source_features.detach(),
            source_labels,
            target_features.detach(),
            target_labels,
            float(variance_epsilon),
        )
        denominator = source["variance"] + target["variance"]
        delta = (source["mean"] - target["mean"]).square() / denominator.clamp_min(
            float(variance_epsilon)
        )
        gate = torch.exp(-delta / float(tau_g)).clamp(0.0, 1.0)
        insufficient = target["count"] < 2
        gate[insufficient] = 0.0
        return cls(
            gate,
            source["mean"],
            target["mean"],
            tau_g,
            variance_epsilon,
            scale_bounds,
            transport_components,
        )

    def with_gate_mode(self, mode: str) -> "RGCPTTransfer":
        import torch

        if mode == "risk":
            gate = self.gate
        elif mode == "all_one":
            gate = torch.ones_like(self.gate)
        elif mode == "all_zero":
            gate = torch.zeros_like(self.gate)
        elif mode == "global":
            gate = self.r_class[:, None, None].expand_as(self.gate)
        elif mode == "permuted_labels":
            gate = self.gate.flip(0)
        else:
            raise ValueError(f"Unknown gate_mode {mode!r}")
        return RGCPTTransfer(
            gate,
            self.pilot_source_mean,
            self.pilot_target_mean,
            self.tau_g,
            self.variance_epsilon,
            self.scale_bounds,
            self.transport_components,
        )

    def to(self, device) -> "RGCPTTransfer":
        return RGCPTTransfer(
            self.gate.to(device),
            self.pilot_source_mean.to(device),
            self.pilot_target_mean.to(device),
            self.tau_g,
            self.variance_epsilon,
            self.scale_bounds,
            self.transport_components,
        )

    def parameters(self):
        return iter(())

    def current_statistics(self, source_features, source_labels, target_features, target_labels):
        source, target = _paired_shrunk_statistics(
            source_features,
            source_labels,
            target_features,
            target_labels,
            self.variance_epsilon,
        )
        return RGCPTStatistics(
            source_mean=source["mean"],
            target_mean=target["mean"],
            source_std=source["std"],
            target_std=target["std"],
            source_count=source["count"],
            target_count=target["count"],
        ).as_dict()

    def forward_source(self, source_features, source_labels, current_statistics):
        gate = self.gate.to(source_features.device)[source_labels]
        source_mean = current_statistics["source_mean"][source_labels]
        target_mean = current_statistics["target_mean"][source_labels]
        source_std = current_statistics["source_std"][source_labels]
        target_std = current_statistics["target_std"][source_labels]
        low, high = self.scale_bounds
        scale = ((target_std + self.variance_epsilon) / (source_std + self.variance_epsilon)).clamp(
            low, high
        )
        mean_term = target_mean - source_mean
        scale_term = (scale - 1.0) * (source_features - source_mean)
        if self.transport_components == "mean":
            scale_term = self._torch.zeros_like(scale_term)
        elif self.transport_components == "scale":
            mean_term = self._torch.zeros_like(mean_term)
        transported = source_features + gate * (mean_term + scale_term)
        weights = self.r_class.to(source_features.device)[source_labels]
        return transported, weights

    def metadata(self) -> dict[str, Any]:
        return {
            "gate_shape": list(self.gate.shape),
            "gate_min": float(self.gate.min().cpu()),
            "gate_max": float(self.gate.max().cpu()),
            "gate_mean": float(self.gate.mean().cpu()),
            "r_class": [float(value) for value in self.r_class.cpu()],
            "gate_sha256": _tensor_sha256(self.gate),
            "pilot_statistics_sha256": hashlib.sha256(
                bytes.fromhex(_tensor_sha256(self.pilot_source_mean))
                + bytes.fromhex(_tensor_sha256(self.pilot_target_mean))
            ).hexdigest(),
            "tau_g": self.tau_g,
            "variance_epsilon": self.variance_epsilon,
            "scale_bounds": list(self.scale_bounds),
            "transport_components": self.transport_components,
            "gate": self.gate.cpu().tolist(),
        }


def _as_tensor(values: np.ndarray, device, dtype=None):
    import torch

    tensor = torch.from_numpy(np.asarray(values))
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor.to(device)


def _extract_all_features(model, x, device, batch_size: int):
    import torch

    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), max(1, int(batch_size))):
            batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            features = model.forward_features(batch)
            if hasattr(model, "transport_features"):
                features = model.transport_features(features)
            outputs.append(features)
    return torch.cat(outputs, dim=0)


def _fit_transfer(model, x_me, y_me, x_mi, y_mi, device, config):
    import torch

    batch_size = int(config["deep_training"]["batch_size"])
    source_features = _extract_all_features(model, x_me, device, batch_size)
    target_features = _extract_all_features(model, x_mi, device, batch_size)
    transfer_config = config["rgcpt"]
    transfer = RGCPTTransfer.fit_pilot(
        source_features,
        _as_tensor(y_me, device, torch.long),
        target_features,
        _as_tensor(y_mi, device, torch.long),
        tau_g=float(transfer_config["tau_g"]),
        variance_epsilon=float(transfer_config.get("variance_epsilon", 1e-5)),
        scale_bounds=tuple(transfer_config.get("scale_bounds", [0.5, 2.0])),
        transport_components=str(transfer_config.get("transport_components", "both")),
    )
    return transfer.with_gate_mode(str(transfer_config.get("gate_mode", "risk"))).to(device)


def _current_statistics(model, transfer, x_me, y_me, x_mi, y_mi, device, batch_size: int):
    import torch

    source_features = _extract_all_features(model, x_me, device, batch_size)
    target_features = _extract_all_features(model, x_mi, device, batch_size)
    return transfer.current_statistics(
        source_features,
        _as_tensor(y_me, device, torch.long),
        target_features,
        _as_tensor(y_mi, device, torch.long),
    )


def _validation_loss(model, x, y, device, batch_size: int) -> tuple[float, float]:
    import torch

    model.eval()
    total_loss = 0.0
    total_correct = 0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for start in range(0, len(x), max(1, int(batch_size))):
            x_batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            y_batch = _as_tensor(y[start : start + batch_size], device, torch.long)
            logits = model(x_batch)
            total_loss += float(criterion(logits, y_batch))
            total_correct += int((logits.argmax(dim=1) == y_batch).sum())
    return total_loss / len(y), total_correct / len(y)


def _adapt_epochs(
    model,
    transfer,
    x_me,
    y_me,
    x_mi,
    y_mi,
    device,
    training_config,
    lambda_me: float,
    seed: int,
    epochs: int,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
):
    import torch

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config["finetune_learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    batch_size = max(1, int(training_config["batch_size"]))
    rng = np.random.default_rng(seed)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    best_epoch = 1
    stale = 0
    history = []
    for epoch in range(1, max(1, int(epochs)) + 1):
        target_order = rng.permutation(len(y_mi))
        source_order = rng.permutation(len(y_me))
        source_cursor = 0
        epoch_target_loss = 0.0
        epoch_source_loss = 0.0
        seen_target = 0
        for start in range(0, len(target_order), batch_size):
            current = _current_statistics(
                model, transfer, x_me, y_me, x_mi, y_mi, device, batch_size
            )
            target_indices = target_order[start : start + batch_size]
            count = len(target_indices)
            if source_cursor + count > len(source_order):
                source_order = rng.permutation(len(y_me))
                source_cursor = 0
            source_indices = source_order[source_cursor : source_cursor + count]
            source_cursor += count

            model.train()
            _freeze_batch_norm_running_stats(model)
            optimizer.zero_grad(set_to_none=True)
            target_x = _as_tensor(x_mi[target_indices], device, torch.float32)
            target_y = _as_tensor(y_mi[target_indices], device, torch.long)
            source_x = _as_tensor(x_me[source_indices], device, torch.float32)
            source_y = _as_tensor(y_me[source_indices], device, torch.long)
            if hasattr(model, "training_loss"):
                target_loss, target_logits, _ = model.training_loss(
                    target_x,
                    target_y,
                    lambda logits, labels: criterion(logits, labels).mean(),
                    training_config.get("hetr_auxiliary_losses"),
                )
            else:
                target_logits = model(target_x)
                target_loss = criterion(target_logits, target_y).mean()
            source_features = model.forward_features(source_x)
            source_transport = (
                model.transport_features(source_features)
                if hasattr(model, "transport_features")
                else source_features
            )
            transported, weights = transfer.forward_source(source_transport, source_y, current)
            source_classification_features = (
                model.replace_transport_features(source_features, transported)
                if hasattr(model, "replace_transport_features")
                else transported
            )
            source_logits = model.classify_features(source_classification_features)
            source_loss = (criterion(source_logits, source_y) * weights).mean()
            loss = target_loss + float(lambda_me) * source_loss
            loss.backward()
            optimizer.step()
            epoch_target_loss += float(target_loss.detach()) * count
            epoch_source_loss += float(source_loss.detach()) * count
            seen_target += count

        row = {
            "epoch": float(epoch),
            "target_loss": epoch_target_loss / seen_target,
            "source_loss": epoch_source_loss / seen_target,
        }
        if validation is not None:
            validation_loss, validation_accuracy = _validation_loss(
                model, validation[0], validation[1], device, batch_size
            )
            row["validation_loss"] = validation_loss
            row["validation_accuracy"] = validation_accuracy
            if validation_loss < best_loss - float(training_config["min_delta"]):
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        history.append(row)
        if validation is not None and stale >= int(training_config["patience"]):
            break
    if validation is None:
        return copy.deepcopy(model.state_dict()), int(epochs), None, history
    return best_state, best_epoch, best_loss, history


def _selection_run(
    encoder_variant,
    initial_state,
    x_me,
    y_me,
    x_fit,
    y_fit,
    x_validation,
    y_validation,
    sfreq,
    config,
    seed,
    device,
):
    model = build_transfer_model(encoder_variant, x_me.shape[1], x_me.shape[2], sfreq)
    model.load_state_dict(initial_state)
    model.to(device)
    transfer = _fit_transfer(model, x_me, y_me, x_fit, y_fit, device, config)
    state, best_epoch, best_loss, history = _adapt_epochs(
        model,
        transfer,
        x_me,
        y_me,
        x_fit,
        y_fit,
        device,
        config["deep_training"],
        float(config["rgcpt"]["lambda_me"]),
        seed,
        int(config["deep_training"]["max_epochs"]),
        validation=(x_validation, y_validation),
    )
    return state, transfer, best_epoch, best_loss, history


def _predict(model, x, device, batch_size: int) -> np.ndarray:
    import torch

    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), max(1, int(batch_size))):
            logits = model(_as_tensor(x[start : start + batch_size], device, torch.float32))
            outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _candidate_configs(config: dict[str, Any]) -> list[dict[str, Any]]:
    transfer_config = config["rgcpt"]
    mode = str(transfer_config.get("hyperparameter_selection", "fixed"))
    if mode == "fixed":
        pairs = [(float(transfer_config["tau_g"]), float(transfer_config["lambda_me"]))]
    elif mode == "inner_validation":
        tau_values = [float(value) for value in transfer_config["tau_g_candidates"]]
        lambda_values = [float(value) for value in transfer_config["lambda_me_candidates"]]
        pairs = [(tau, lambda_me) for tau in tau_values for lambda_me in lambda_values]
    else:
        raise ValueError(f"Unknown rgcpt.hyperparameter_selection {mode!r}")
    candidates = []
    for tau_g, lambda_me in pairs:
        candidate = copy.deepcopy(config)
        candidate["rgcpt"]["tau_g"] = tau_g
        candidate["rgcpt"]["lambda_me"] = lambda_me
        candidates.append(candidate)
    return candidates


def fit_predict_rgcpt(
    encoder_variant: str,
    x_me: np.ndarray,
    y_me: np.ndarray,
    x_mi_fit: np.ndarray,
    y_mi_fit: np.ndarray,
    x_mi_validation: np.ndarray,
    y_mi_validation: np.ndarray,
    x_mi_selected: np.ndarray,
    y_mi_selected: np.ndarray,
    x_mi_test: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    seed: int,
    requested_device: str,
    initial_state: dict[str, Any] | None,
    source_standardizer: ChannelStandardizer | None,
    epoch_selection_folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if initial_state is None or source_standardizer is None:
        raise ValueError("RGCPT requires an ME-pretrained state and source standardizer")
    if encoder_variant not in TRANSFER_ENCODERS:
        raise ValueError(f"Unknown encoder_variant {encoder_variant!r}")
    seed_everything(seed)
    device = _device(requested_device)
    x_me_std = source_standardizer.transform(x_me)
    x_fit_std = source_standardizer.transform(x_mi_fit)
    x_validation_std = source_standardizer.transform(x_mi_validation)
    x_selected_std = source_standardizer.transform(x_mi_selected)
    x_test_std = source_standardizer.transform(x_mi_test)

    candidate_outcomes = []
    candidate_configs = _candidate_configs(config)
    if epoch_selection_folds:
        for candidate_index, candidate_config in enumerate(candidate_configs):
            candidate_epochs = []
            candidate_losses = []
            fold_details = []
            for fold_index, (fit_local, validation_local) in enumerate(epoch_selection_folds):
                fit_local = np.asarray(fit_local, dtype=np.int64)
                validation_local = np.asarray(validation_local, dtype=np.int64)
                if set(fit_local.tolist()) & set(validation_local.tolist()):
                    raise ValueError("Epoch-selection fit and validation indices overlap")
                if set(fit_local.tolist()) | set(validation_local.tolist()) != set(
                    range(len(y_mi_selected))
                ):
                    raise ValueError("Epoch-selection fold does not partition selected MI trials")
                _, transfer, selected_epoch, best_loss, history = _selection_run(
                    encoder_variant,
                    initial_state,
                    x_me_std,
                    y_me,
                    x_selected_std[fit_local],
                    y_mi_selected[fit_local],
                    x_selected_std[validation_local],
                    y_mi_selected[validation_local],
                    sfreq,
                    candidate_config,
                    seed + 100_003 * candidate_index + 1009 * (fold_index + 1),
                    device,
                )
                candidate_epochs.append(int(selected_epoch))
                candidate_losses.append(float(best_loss))
                pilot_metadata = transfer.metadata()
                pilot_metadata.pop("gate", None)
                fold_details.append(
                    {
                        "fold": fold_index,
                        "fit_trials": int(len(fit_local)),
                        "validation_trials": int(len(validation_local)),
                        "selected_epochs": int(selected_epoch),
                        "best_validation_loss": float(best_loss),
                        "epochs_observed": len(history),
                        "pilot": pilot_metadata,
                    }
                )
            candidate_outcomes.append(
                {
                    "config": candidate_config,
                    "tau_g": float(candidate_config["rgcpt"]["tau_g"]),
                    "lambda_me": float(candidate_config["rgcpt"]["lambda_me"]),
                    "validation_loss": float(np.mean(candidate_losses)),
                    "selected_epochs": max(
                        1, int(np.floor(float(np.median(candidate_epochs)) + 0.5))
                    ),
                    "folds": fold_details,
                }
            )
        selection_mode = "stratified_kfold"
        pilot_scope = "MI stratified inner-fold fit trials"
        validation_trials = int(sum(len(value[1]) for value in epoch_selection_folds))
        fit_trials = int(min(len(value[0]) for value in epoch_selection_folds))
    else:
        for candidate_index, candidate_config in enumerate(candidate_configs):
            _, transfer, candidate_epoch, candidate_loss, history = _selection_run(
                encoder_variant,
                initial_state,
                x_me_std,
                y_me,
                x_fit_std,
                y_mi_fit,
                x_validation_std,
                y_mi_validation,
                sfreq,
                candidate_config,
                seed + 100_003 * candidate_index,
                device,
            )
            pilot_metadata = transfer.metadata()
            pilot_metadata.pop("gate", None)
            candidate_outcomes.append(
                {
                    "config": candidate_config,
                    "tau_g": float(candidate_config["rgcpt"]["tau_g"]),
                    "lambda_me": float(candidate_config["rgcpt"]["lambda_me"]),
                    "validation_loss": float(candidate_loss),
                    "selected_epochs": int(candidate_epoch),
                    "folds": [
                        {
                            "fold": 0,
                            "fit_trials": int(len(y_mi_fit)),
                            "validation_trials": int(len(y_mi_validation)),
                            "selected_epochs": int(candidate_epoch),
                            "best_validation_loss": float(candidate_loss),
                            "epochs_observed": len(history),
                            "pilot": pilot_metadata,
                        }
                    ],
                }
            )
        selection_mode = "holdout"
        pilot_scope = "MI inner-fit trials"
        validation_trials = int(len(y_mi_validation))
        fit_trials = int(len(y_mi_fit))

    selected_candidate = min(
        candidate_outcomes,
        key=lambda value: (value["validation_loss"], value["tau_g"], value["lambda_me"]),
    )
    selected_config = selected_candidate["config"]
    selected_epochs = int(selected_candidate["selected_epochs"])
    best_validation_loss = float(selected_candidate["validation_loss"])
    selection_details = selected_candidate["folds"]

    final_model = build_transfer_model(
        encoder_variant, x_me_std.shape[1], x_me_std.shape[2], sfreq
    )
    final_model.load_state_dict(initial_state)
    final_model.to(device)
    final_transfer = _fit_transfer(
        final_model, x_me_std, y_me, x_selected_std, y_mi_selected, device, selected_config
    )
    final_state, _, _, final_history = _adapt_epochs(
        final_model,
        final_transfer,
        x_me_std,
        y_me,
        x_selected_std,
        y_mi_selected,
        device,
        selected_config["deep_training"],
        float(selected_config["rgcpt"]["lambda_me"]),
        seed,
        selected_epochs,
        validation=None,
    )
    final_model.load_state_dict(final_state)
    final_current = _current_statistics(
        final_model,
        final_transfer,
        x_me_std,
        y_me,
        x_selected_std,
        y_mi_selected,
        device,
        int(config["deep_training"]["batch_size"]),
    )
    probabilities = _predict(
        final_model,
        x_test_std,
        device,
        int(config["deep_training"]["batch_size"]),
    )
    final_transfer_metadata = final_transfer.metadata()
    current_digest = hashlib.sha256()
    for key in ("source_mean", "target_mean", "source_std", "target_std"):
        current_digest.update(bytes.fromhex(_tensor_sha256(final_current[key])))
    source_weights = final_transfer.r_class.cpu().numpy()[np.asarray(y_me, dtype=np.int64)]
    metadata = {
        "fit_trials": fit_trials,
        "validation_trials": validation_trials,
        "selected_trials": int(len(y_mi_selected)),
        "source_trials": int(len(y_me)),
        "selected_epochs": int(selected_epochs),
        "best_validation_loss": float(best_validation_loss),
        "epoch_selection": {
            "mode": selection_mode,
            "aggregation": "median_best_epoch" if epoch_selection_folds else "single_holdout_best_epoch",
            "folds": selection_details,
        },
        "hyperparameter_selection": {
            "mode": str(config["rgcpt"].get("hyperparameter_selection", "fixed")),
            "selected_tau_g": float(selected_config["rgcpt"]["tau_g"]),
            "selected_lambda_me": float(selected_config["rgcpt"]["lambda_me"]),
            "candidates": [
                {
                    "tau_g": float(value["tau_g"]),
                    "lambda_me": float(value["lambda_me"]),
                    "validation_loss": float(value["validation_loss"]),
                    "selected_epochs": int(value["selected_epochs"]),
                }
                for value in candidate_outcomes
            ],
        },
        "pilot_scope": pilot_scope,
        "adaptation_scope": "ME source + MI inner-fit trials",
        "final_pilot_scope": "all selected MI trials",
        "test_statistics_fitted": False,
        "normalization": {
            "selection_fit_scope": "ME source",
            "final_fit_scope": "ME source",
            "selection": source_standardizer.to_dict(),
            "final": source_standardizer.to_dict(),
            "test_statistics_fitted": False,
        },
        "lambda_me": float(selected_config["rgcpt"]["lambda_me"]),
        "transfer_parameter_count": 0,
        "source_weight_sum": float(source_weights.sum()),
        "transport_stats_sha256": current_digest.hexdigest(),
        "gate_sha256": final_transfer_metadata["gate_sha256"],
        "pilot": final_transfer_metadata,
        "final_history": final_history,
    }
    return probabilities, metadata
