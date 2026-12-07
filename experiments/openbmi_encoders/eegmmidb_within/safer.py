from __future__ import annotations

from typing import Any

import numpy as np


SAFER_VARIANTS: tuple[str, ...] = (
    "safer",
    "safer_energy_only",
    "safer_dynamics_only",
    "safer_no_dynamic_temporal",
    "safer_whole_pool",
    "safer_transport_all",
)


def build_safer_model(
    n_chans: int,
    n_times: int,
    sfreq: float,
    encoder_variant: str = "safer",
):
    """Build the complete SAFER-v2 representation used by every experiment.

    SAFER retains an EEGNet-style free temporal/depthwise-spatial front-end and
    factorizes its response into a log-energy stream for RGCPT and a signed
    temporal-dynamics stream that bypasses transport.
    """

    import torch

    if encoder_variant not in SAFER_VARIANTS:
        raise ValueError(f"Unknown SAFER variant {encoder_variant!r}")
    if n_chans != 64 or n_times != 640 or not np.isclose(float(sfreq), 160.0):
        raise ValueError(
            "SAFER is registered only for the frozen EEGMMIDB input "
            f"[64, 640] at 160 Hz, got [{n_chans}, {n_times}] at {sfreq} Hz"
        )

    energy_only = encoder_variant == "safer_energy_only"
    dynamics_only = encoder_variant == "safer_dynamics_only"
    no_dynamic_temporal = encoder_variant == "safer_no_dynamic_temporal"
    whole_pool = encoder_variant == "safer_whole_pool"
    transport_all = encoder_variant == "safer_transport_all"

    temporal_filters = 8
    depth_multiplier = 2
    spatial_channels = temporal_filters * depth_multiplier
    energy_channels = 0 if dynamics_only else spatial_channels
    dynamics_channels = 0 if energy_only else 8
    full_feature_channels = energy_channels + dynamics_channels
    registered_transport_channels = (
        full_feature_channels if transport_all else energy_channels
    )
    registered_context_channels = full_feature_channels - registered_transport_channels
    temporal_kernel = 65
    dynamics_kernel = 15
    feature_tokens = 20
    pooling_kernel = n_times // feature_tokens

    class MaxNormConv2d(torch.nn.Conv2d):
        def __init__(self, *args: Any, max_norm: float, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.max_norm = float(max_norm)

        def forward(self, value):
            # Use a differentiable, non-mutating normalized view.  Mutating
            # ``self.weight`` here breaks autograd when RGCPT performs several
            # feature/classification forwards before one backward pass.
            normalized_weight = self.weight.renorm(
                p=2,
                dim=0,
                maxnorm=self.max_norm,
            )
            return torch.nn.functional.conv2d(
                value,
                normalized_weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )

    classifier_segments = 1 if whole_pool else 4

    class SAFERModel(torch.nn.Module):
        transfer_parameter_count = 0
        feature_channels = full_feature_channels
        feature_tokens = 20
        transport_channels = registered_transport_channels
        context_channels = registered_context_channels

        def __init__(self):
            super().__init__()
            self.encoder_variant = encoder_variant
            self.feature_channels = int(type(self).feature_channels)
            self.feature_tokens = int(type(self).feature_tokens)
            self.transport_channels = int(type(self).transport_channels)
            self.context_channels = int(type(self).context_channels)
            self.temporal_filters = temporal_filters
            self.depth_multiplier = depth_multiplier
            self.classifier_segments = classifier_segments

            self.temporal = torch.nn.Conv2d(
                1,
                temporal_filters,
                kernel_size=(1, temporal_kernel),
                padding=(0, temporal_kernel // 2),
                bias=False,
            )
            self.temporal_norm = torch.nn.BatchNorm2d(temporal_filters)
            self.spatial = MaxNormConv2d(
                temporal_filters,
                spatial_channels,
                kernel_size=(n_chans, 1),
                groups=temporal_filters,
                bias=False,
                max_norm=1.0,
            )
            self.spatial_norm = torch.nn.BatchNorm2d(spatial_channels)
            self.activation = torch.nn.ELU()

            if not dynamics_only:
                self.energy_pool = torch.nn.AvgPool1d(
                    kernel_size=pooling_kernel,
                    stride=pooling_kernel,
                )
                self.energy_norm = torch.nn.BatchNorm1d(spatial_channels)

            if not energy_only:
                if not no_dynamic_temporal:
                    self.dynamics_depthwise = torch.nn.Conv1d(
                        spatial_channels,
                        spatial_channels,
                        kernel_size=dynamics_kernel,
                        padding=dynamics_kernel // 2,
                        groups=spatial_channels,
                        bias=False,
                    )
                self.dynamics_pointwise = torch.nn.Conv1d(
                    spatial_channels,
                    dynamics_channels,
                    kernel_size=1,
                    bias=False,
                )
                self.dynamics_norm = torch.nn.BatchNorm1d(dynamics_channels)
                self.dynamics_activation = torch.nn.ELU()
                self.dynamics_pool = torch.nn.AvgPool1d(
                    kernel_size=pooling_kernel,
                    stride=pooling_kernel,
                )

            self.dropout = torch.nn.Dropout(p=0.25)
            self.classifier = torch.nn.Linear(
                self.classifier_segments * self.feature_channels,
                2,
            )

        def _segment_pool(self, features):
            if features.ndim != 3 or features.shape[-1] != feature_tokens:
                raise ValueError(
                    f"SAFER segment pooling expected [batch, channels, {feature_tokens}], "
                    f"got {tuple(features.shape)}"
                )
            if self.classifier_segments == 1:
                return features.mean(dim=-1)
            return torch.cat(
                [features[..., start : start + 5].mean(dim=-1) for start in (0, 5, 10, 15)],
                dim=1,
            )

        def front_end(self, x):
            if x.ndim != 3 or tuple(x.shape[1:]) != (n_chans, n_times):
                raise ValueError(
                    f"SAFER expected [batch, {n_chans}, {n_times}], got {tuple(x.shape)}"
                )
            values = x.unsqueeze(1)
            values = self.temporal_norm(self.temporal(values))
            values = self.activation(self.spatial_norm(self.spatial(values)))
            if values.shape[2] != 1:
                raise RuntimeError(f"Unexpected SAFER spatial feature shape {tuple(values.shape)}")
            return values.squeeze(2)

        def forward_streams(self, x):
            response = self.front_end(x)
            energy = None
            dynamics = None
            if not dynamics_only:
                energy = self.energy_pool(response.square()).clamp_min(1e-6).log()
                energy = self.energy_norm(energy)
            if not energy_only:
                dynamics = response
                if not no_dynamic_temporal:
                    dynamics = self.dynamics_depthwise(dynamics)
                dynamics = self.dynamics_pointwise(dynamics)
                dynamics = self.dynamics_activation(self.dynamics_norm(dynamics))
                dynamics = self.dynamics_pool(dynamics)
            expected = (x.shape[0], feature_tokens)
            for name, stream in (("energy", energy), ("dynamics", dynamics)):
                if stream is not None and tuple(stream.shape[::2]) != expected:
                    raise RuntimeError(
                        "SAFER fixed pooling must produce exactly 20 tokens; got "
                        f"{name}={tuple(stream.shape)}"
                    )
            return energy, dynamics

        def forward_features(self, x):
            energy, dynamics = self.forward_streams(x)
            streams = [stream for stream in (energy, dynamics) if stream is not None]
            return torch.cat(streams, dim=1) if len(streams) > 1 else streams[0]

        def _validate_features(self, features) -> None:
            if features.ndim != 3 or tuple(features.shape[1:]) != (
                self.feature_channels,
                self.feature_tokens,
            ):
                raise ValueError(
                    f"SAFER expected feature tensor [batch, {self.feature_channels}, "
                    f"{self.feature_tokens}], got {tuple(features.shape)}"
                )

        def transport_features(self, features):
            self._validate_features(features)
            return features[:, : self.transport_channels]

        def context_features(self, features):
            self._validate_features(features)
            return features[:, self.transport_channels :]

        def replace_transport_features(self, features, transported):
            self._validate_features(features)
            expected = features[:, : self.transport_channels]
            if transported.shape != expected.shape:
                raise ValueError(
                    f"Transported SAFER stream has shape {tuple(transported.shape)}, "
                    f"expected {tuple(expected.shape)}"
                )
            return torch.cat((transported, features[:, self.transport_channels :]), dim=1)

        def classify_features(self, features):
            self._validate_features(features)
            pooled = self._segment_pool(features)
            return self.classifier(self.dropout(pooled))

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return SAFERModel()


def safer_architecture_metadata(encoder_variant: str = "safer") -> dict[str, object]:
    if encoder_variant not in SAFER_VARIANTS:
        raise ValueError(f"Unknown SAFER variant {encoder_variant!r}")
    return {
        "representation": "spatially_adaptive_frequency_energy_residual_encoder",
        "encoder_variant": encoder_variant,
        "temporal_filters": 8,
        "temporal_kernel_samples": 65,
        "depth_multiplier": 2,
        "spatial_max_norm": 1.0,
        "transport_stream": (
            "log_energy_and_signed_dynamics"
            if encoder_variant == "safer_transport_all"
            else "none"
            if encoder_variant == "safer_dynamics_only"
            else "log_energy"
        ),
        "transport_channels": (
            24
            if encoder_variant == "safer_transport_all"
            else 0
            if encoder_variant == "safer_dynamics_only"
            else 16
        ),
        "context_stream": (
            "none"
            if encoder_variant in {"safer_energy_only", "safer_transport_all"}
            else "signed_depthwise_temporal_dynamics"
        ),
        "context_channels": (
            0
            if encoder_variant in {"safer_energy_only", "safer_transport_all"}
            else 8
        ),
        "dynamics_kernel_samples": (
            0
            if encoder_variant in {"safer_energy_only", "safer_no_dynamic_temporal"}
            else 15
        ),
        "dynamics_temporal_refinement": encoder_variant
        not in {"safer_energy_only", "safer_no_dynamic_temporal"},
        "pooling_kernel_samples": 32,
        "temporal_tokens": 20,
        "classifier_segments": 1 if encoder_variant == "safer_whole_pool" else 4,
        "dropout": 0.25,
        "batch_norm": True,
        "external_pretraining": False,
        "fallback_path": False,
    }
