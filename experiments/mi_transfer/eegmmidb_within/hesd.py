from __future__ import annotations

import math
from typing import Iterable

import numpy as np


HESD_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (4.0, 8.0),
    (8.0, 10.0),
    (10.0, 13.0),
    (13.0, 20.0),
    (20.0, 30.0),
    (30.0, 40.0),
)

# Canonical PhysioNet EEGMMIDB channel order. EDF/FIF channel labels are
# normalized case-insensitively and with the historical trailing dots removed
# before comparison.
EEGMMIDB_CHANNELS: tuple[str, ...] = (
    "Fc5", "Fc3", "Fc1", "Fcz", "Fc2", "Fc4", "Fc6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "Cp5", "Cp3", "Cp1", "Cpz", "Cp2", "Cp4", "Cp6",
    "Fp1", "Fpz", "Fp2", "Af7", "Af3", "Afz", "Af4", "Af8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "Ft7", "Ft8", "T7", "T8", "T9", "T10", "Tp7", "Tp8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "Po7", "Po3", "Poz", "Po4", "Po8", "O1", "Oz", "O2", "Iz",
)

EEGMMIDB_LEFT_RIGHT_PAIRS: tuple[tuple[str, str], ...] = (
    ("Fc5", "Fc6"), ("Fc3", "Fc4"), ("Fc1", "Fc2"),
    ("C5", "C6"), ("C3", "C4"), ("C1", "C2"),
    ("Cp5", "Cp6"), ("Cp3", "Cp4"), ("Cp1", "Cp2"),
    ("Fp1", "Fp2"), ("Af7", "Af8"), ("Af3", "Af4"),
    ("F7", "F8"), ("F5", "F6"), ("F3", "F4"), ("F1", "F2"),
    ("Ft7", "Ft8"), ("T7", "T8"), ("T9", "T10"),
    ("Tp7", "Tp8"), ("P7", "P8"), ("P5", "P6"),
    ("P3", "P4"), ("P1", "P2"), ("Po7", "Po8"),
    ("Po3", "Po4"), ("O1", "O2"),
)

EEGMMIDB_MIDLINE: tuple[str, ...] = (
    "Fcz", "Fpz", "Afz", "Fz", "Cz", "Cpz", "Pz", "Poz", "Oz", "Iz",
)

HESD_VARIANTS: tuple[str, ...] = (
    "hesd",
    "hesd_free_head",
    "hesd_unshared",
    "hesd_power_difference",
    "hesd_no_center",
    "hesd_signed_average",
    "hesd_no_odd",
    "hesd_no_even",
)


def _normalize_channel_name(value: str) -> str:
    return str(value).strip().rstrip(".").casefold()


def validate_eegmmidb_channel_order(ch_names: Iterable[str]) -> None:
    raw_names = tuple(ch_names)
    observed = tuple(_normalize_channel_name(value) for value in raw_names)
    expected = tuple(_normalize_channel_name(value) for value in EEGMMIDB_CHANNELS)
    if observed != expected:
        mismatch = next(
            (
                index,
                EEGMMIDB_CHANNELS[index] if index < len(expected) else "<missing>",
                raw_names[index] if index < len(observed) else "<missing>",
            )
            for index in range(max(len(expected), len(observed)))
            if index >= len(expected)
            or index >= len(observed)
            or expected[index] != observed[index]
        )
        raise ValueError(
            "HESD requires the canonical 64-channel EEGMMIDB order; "
            f"first mismatch at index {mismatch[0]}: expected {mismatch[1]!r}, "
            f"found {mismatch[2]!r}"
        )


def _channel_indices() -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    lookup = {name: index for index, name in enumerate(EEGMMIDB_CHANNELS)}
    left = tuple(lookup[left_name] for left_name, _ in EEGMMIDB_LEFT_RIGHT_PAIRS)
    right = tuple(lookup[right_name] for _, right_name in EEGMMIDB_LEFT_RIGHT_PAIRS)
    midline = tuple(lookup[name] for name in EEGMMIDB_MIDLINE)
    if len(left) != 27 or len(right) != 27 or len(midline) != 10:
        raise RuntimeError("Invalid HESD hemispheric channel decomposition")
    if len(set(left + right + midline)) != 64:
        raise RuntimeError("HESD channel decomposition must cover every channel exactly once")
    return left, right, midline


def reflection_index() -> tuple[int, ...]:
    left, right, _ = _channel_indices()
    reflected = list(range(len(EEGMMIDB_CHANNELS)))
    for left_index, right_index in zip(left, right):
        reflected[left_index] = right_index
        reflected[right_index] = left_index
    return tuple(reflected)


def reflect_eeg(value):
    """Swap homologous left/right electrodes on a [..., channel, time] tensor."""
    import torch

    if value.ndim < 2 or value.shape[-2] != len(EEGMMIDB_CHANNELS):
        raise ValueError(
            f"Expected [..., {len(EEGMMIDB_CHANNELS)}, time], got {tuple(value.shape)}"
        )
    index = torch.as_tensor(reflection_index(), dtype=torch.long, device=value.device)
    return value.index_select(-2, index)


def _fir_filterbank(sfreq: float, num_taps: int = 129) -> np.ndarray:
    from scipy.signal import firwin

    filters = [
        firwin(
            num_taps,
            [low, high],
            pass_zero=False,
            fs=float(sfreq),
            window="hamming",
        )
        for low, high in HESD_BANDS_HZ
    ]
    return np.asarray(filters, dtype=np.float32)[:, None, :]


def _segment_pool(features, segments: int = 4):
    import torch

    if features.ndim != 3 or features.shape[-1] != 20:
        raise ValueError(f"Expected feature map [batch, channels, 20], got {tuple(features.shape)}")
    if segments != 4:
        raise ValueError("HESD uses four fixed non-overlapping temporal segments")
    return torch.cat(
        [features[..., start : start + 5].mean(dim=-1) for start in (0, 5, 10, 15)],
        dim=1,
    )


def build_hesd_model(
    n_chans: int,
    n_times: int,
    sfreq: float,
    encoder_variant: str = "hesd",
):
    import torch
    import torch.nn.functional as functional

    if encoder_variant not in HESD_VARIANTS:
        raise ValueError(f"Unknown HESD variant {encoder_variant!r}")
    if n_chans != 64 or n_times != 640 or not np.isclose(float(sfreq), 160.0):
        raise ValueError(
            "HESD is registered only for the frozen EEGMMIDB input "
            f"[64, 640] at 160 Hz, got [{n_chans}, {n_times}] at {sfreq} Hz"
        )

    left_indices, right_indices, midline_indices = _channel_indices()
    n_bands = len(HESD_BANDS_HZ)
    n_projections = 3
    stream_channels = n_bands * n_projections
    no_odd = encoder_variant == "hesd_no_odd"
    no_even = encoder_variant == "hesd_no_even"
    unshared = encoder_variant == "hesd_unshared"
    free_head = encoder_variant == "hesd_free_head"

    class HESDModel(torch.nn.Module):
        transfer_parameter_count = 0
        feature_tokens = 20
        common_channels = 0 if no_even else stream_channels
        odd_channels = 0 if no_odd else stream_channels
        feature_channels = common_channels + odd_channels

        def __init__(self):
            super().__init__()
            self.encoder_variant = encoder_variant
            self.feature_channels = int(type(self).feature_channels)
            self.common_channels = int(type(self).common_channels)
            self.odd_channels = int(type(self).odd_channels)
            self.register_buffer(
                "fir_filters",
                torch.from_numpy(_fir_filterbank(float(sfreq))),
                persistent=True,
            )
            self.register_buffer(
                "left_indices",
                torch.as_tensor(left_indices, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "right_indices",
                torch.as_tensor(right_indices, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "midline_indices",
                torch.as_tensor(midline_indices, dtype=torch.long),
                persistent=False,
            )

            if unshared:
                self.left_weights = torch.nn.Parameter(torch.empty(n_bands, n_projections, 27))
                self.right_weights = torch.nn.Parameter(torch.empty(n_bands, n_projections, 27))
            else:
                self.pair_weights = torch.nn.Parameter(torch.empty(n_bands, n_projections, 27))
            if not no_even:
                self.midline_weights = torch.nn.Parameter(torch.empty(n_bands, n_projections, 10))

            if not no_even:
                self.common_depthwise = torch.nn.Conv1d(
                    stream_channels,
                    stream_channels,
                    kernel_size=5,
                    padding=2,
                    groups=stream_channels,
                    bias=False,
                )
                self.common_pointwise = torch.nn.Conv1d(
                    stream_channels, stream_channels, kernel_size=1, bias=True
                )
            if not no_odd:
                self.odd_depthwise = torch.nn.Conv1d(
                    stream_channels,
                    stream_channels,
                    kernel_size=5,
                    padding=2,
                    groups=stream_channels,
                    bias=False,
                )
                self.odd_pointwise = torch.nn.Conv1d(
                    stream_channels, stream_channels, kernel_size=1, bias=False
                )
            if not no_even and not no_odd:
                self.common_from_odd_square = torch.nn.Conv1d(
                    stream_channels, stream_channels, kernel_size=1, bias=True
                )
                self.odd_gate_from_common = torch.nn.Conv1d(
                    stream_channels, stream_channels, kernel_size=1, bias=True
                )

            pooled_common = 4 * self.common_channels
            pooled_odd = 4 * self.odd_channels
            if no_odd or free_head or unshared:
                self.classifier = torch.nn.Linear(pooled_common + pooled_odd, 2)
            else:
                self.odd_classifier_weight = torch.nn.Parameter(torch.empty(pooled_odd))
                if no_even:
                    self.register_parameter("common_gate_weight", None)
                    self.register_parameter("common_gate_bias", None)
                else:
                    self.common_gate_weight = torch.nn.Parameter(torch.zeros(pooled_common))
                    self.common_gate_bias = torch.nn.Parameter(torch.zeros(()))
            self.dropout = torch.nn.Dropout(p=0.25)
            self.reset_parameters()

        def reset_parameters(self) -> None:
            if unshared:
                torch.nn.init.xavier_uniform_(self.left_weights)
                torch.nn.init.xavier_uniform_(self.right_weights)
            else:
                torch.nn.init.xavier_uniform_(self.pair_weights)
            if not no_even:
                torch.nn.init.xavier_uniform_(self.midline_weights)
            if hasattr(self, "odd_classifier_weight"):
                torch.nn.init.normal_(self.odd_classifier_weight, mean=0.0, std=0.02)

        @staticmethod
        def _row_normalize(weights):
            return weights / weights.square().sum(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()

        def _band_values(self, x):
            values = x.reshape(x.shape[0] * x.shape[1], 1, x.shape[2])
            padding = int(self.fir_filters.shape[-1] // 2)
            values = functional.pad(values, (padding, padding), mode="reflect")
            values = functional.conv1d(values, self.fir_filters)
            values = values.reshape(x.shape[0], x.shape[1], n_bands, n_times)
            values = values.permute(0, 2, 1, 3).contiguous()
            values = values.reshape(x.shape[0] * n_bands * n_chans, 1, n_times)
            if encoder_variant == "hesd_signed_average":
                values = functional.avg_pool1d(values, kernel_size=32, stride=32)
            else:
                values = functional.avg_pool1d(values.square(), kernel_size=32, stride=32)
            return values.reshape(x.shape[0], n_bands, n_chans, 20)

        def _spatial_decomposition(self, values):
            left = values.index_select(2, self.left_indices)
            right = values.index_select(2, self.right_indices)
            midline = values.index_select(2, self.midline_indices)
            signed = encoder_variant == "hesd_signed_average"
            if signed:
                left_value, right_value, midline_value = left, right, midline
            else:
                left_value = left.clamp_min(0.0).add(1e-8).log()
                right_value = right.clamp_min(0.0).add(1e-8).log()
                midline_value = midline.clamp_min(0.0).add(1e-8).log()

            if unshared:
                left_weights = self._row_normalize(self.left_weights)
                right_weights = self._row_normalize(self.right_weights)
                left_projection = torch.einsum("bfjt,fpj->bfpt", left_value, left_weights)
                right_projection = torch.einsum("bfjt,fpj->bfpt", right_value, right_weights)
                common_pair = 0.5 * (left_projection + right_projection)
                odd = right_projection - left_projection
            else:
                pair_weights = self._row_normalize(self.pair_weights)
                common_pair = torch.einsum(
                    "bfjt,fpj->bfpt", 0.5 * (left_value + right_value), pair_weights
                )
                if encoder_variant == "hesd_power_difference":
                    odd_input = right - left
                else:
                    odd_input = right_value - left_value
                odd = torch.einsum("bfjt,fpj->bfpt", odd_input, pair_weights)

            common = None
            if not no_even:
                midline_weights = self._row_normalize(self.midline_weights)
                common_midline = torch.einsum(
                    "bfjt,fpj->bfpt", midline_value, midline_weights
                )
                common = common_pair + common_midline
                common = common.reshape(common.shape[0], stream_channels, 20)
                if encoder_variant != "hesd_no_center":
                    common = common - common.mean(dim=-1, keepdim=True)
            if no_odd:
                odd = None
            else:
                odd = odd.reshape(odd.shape[0], stream_channels, 20)
            return common, odd

        def _temporal_encode(self, common, odd):
            encoded_common = None
            encoded_odd = None
            if common is not None:
                common_residual = common + self.common_pointwise(self.common_depthwise(common))
                if odd is not None:
                    common_residual = common_residual + self.common_from_odd_square(odd.square())
                encoded_common = functional.gelu(common_residual)
            if odd is not None:
                odd_residual = odd + self.odd_pointwise(self.odd_depthwise(odd))
                encoded_odd = torch.tanh(odd_residual)
                if common is not None:
                    encoded_odd = encoded_odd * torch.sigmoid(self.odd_gate_from_common(common))
            return encoded_common, encoded_odd

        def forward_components(self, x):
            if x.ndim != 3 or tuple(x.shape[1:]) != (n_chans, n_times):
                raise ValueError(f"HESD expected [batch, {n_chans}, {n_times}], got {tuple(x.shape)}")
            common, odd = self._spatial_decomposition(self._band_values(x))
            return self._temporal_encode(common, odd)

        def forward_features(self, x):
            common, odd = self.forward_components(x)
            streams = [value for value in (common, odd) if value is not None]
            return torch.cat(streams, dim=1) if len(streams) > 1 else streams[0]

        def classify_features(self, features):
            if features.ndim != 3 or features.shape[1] != self.feature_channels:
                raise ValueError(
                    f"HESD classifier expected [batch, {self.feature_channels}, 20], "
                    f"got {tuple(features.shape)}"
                )
            dropped = self.dropout(features)
            if self.common_channels:
                common_features = dropped[:, : self.common_channels]
                pooled_common = _segment_pool(common_features)
            else:
                pooled_common = None
            if self.odd_channels:
                odd_features = dropped[:, self.common_channels :]
                pooled_odd = _segment_pool(odd_features)
            else:
                pooled_odd = None
            if hasattr(self, "classifier"):
                pooled = torch.cat(
                    [value for value in (pooled_common, pooled_odd) if value is not None],
                    dim=1,
                )
                return self.classifier(pooled)
            common = pooled_common
            odd = pooled_odd
            decision = (odd * self.odd_classifier_weight).sum(dim=1) / math.sqrt(float(odd.shape[1]))
            if common is not None:
                gate_logit = (
                    (common * self.common_gate_weight).sum(dim=1)
                    / math.sqrt(float(common.shape[1]))
                    + self.common_gate_bias
                )
                decision = decision * (2.0 * torch.sigmoid(gate_logit))
            return torch.stack((-0.5 * decision, 0.5 * decision), dim=1)

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return HESDModel()


def hesd_architecture_metadata(encoder_variant: str) -> dict[str, object]:
    return {
        "representation": "hemispheric_equivariant_spectrotemporal_decomposition",
        "encoder_variant": encoder_variant,
        "bands_hz": [list(value) for value in HESD_BANDS_HZ],
        "fir_taps": 129,
        "left_right_pairs": [list(value) for value in EEGMMIDB_LEFT_RIGHT_PAIRS],
        "midline_channels": list(EEGMMIDB_MIDLINE),
        "spatial_projections_per_band": 3,
        "temporal_tokens": 20,
        "batch_norm": False,
        "external_pretraining": False,
    }
