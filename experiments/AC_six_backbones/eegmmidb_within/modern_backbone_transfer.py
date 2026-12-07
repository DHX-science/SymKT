"""Modern Braindecode backbone benchmark for the SACRE-Cal module.

This module is intentionally separate from the frozen 0.8.1/1.5.0 bundles in
``rgcpt.py``.  The registered models are built from Braindecode 1.5.0 and are
exposed at a common pre-classifier feature boundary ``[batch, channels, time]``.
The experiment runner uses the same within-subject splits as the existing
bundle, but writes to its own artifact root so that old experiments are not
modified.

The five methods implemented here are:

``*_mi_only``
    Target MI training without ME data.
``*_me_finetune``
    ME pretraining followed by target MI fine-tuning.
``*_me_joint``
    Random initialization, supervised ME + target MI joint training.
``*_deep_coral``
    ME pretraining followed by target adaptation with Deep CORAL.
``*_sacre_cal``
    Frozen ME-pretrained representation plus the original SACRE-Cal rule.

No outer-test MI samples are used by training, normalization, CORAL fitting,
or SACRE-Cal calibration.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .deep import ChannelStandardizer, _device
from .domain_baselines import coral_loss
from .metrics import classification_metrics
from .randomness import derive_seed, seed_everything
from .splits import train_validation_indices


MODERN_BACKBONES = (
    "eegnet",
    "msvtnet",
    "fbmsnet",
    "atcnet",
    "eegconformer",
    "eegnex",
    "eegitnet",
    "eegtcnet",
    "signaljepa",
    "cbramod",
)
MODERN_METHOD_KINDS = (
    "mi_only",
    "me_finetune",
    "me_joint",
    "deep_coral",
    "sacre_cal",
)
MODERN_METHODS = tuple(
    f"{backbone}_{kind}"
    for backbone in MODERN_BACKBONES
    for kind in MODERN_METHOD_KINDS
)
MODERN_ME_METHODS = tuple(
    method for method in MODERN_METHODS if not method.endswith("_mi_only")
)
MODERN_TRAINING_METHODS = tuple(
    method for method in MODERN_METHODS if not method.endswith("_sacre_cal")
)


def is_modern_method(method: str) -> bool:
    return method in MODERN_METHODS


def split_method(method: str) -> tuple[str, str]:
    for backbone in MODERN_BACKBONES:
        prefix = f"{backbone}_"
        if method.startswith(prefix):
            kind = method[len(prefix) :]
            if kind in MODERN_METHOD_KINDS:
                return backbone, kind
    raise ValueError(f"Unknown modern backbone method: {method!r}")


def _require_braindecode_150() -> str:
    try:
        version = importlib.metadata.version("braindecode")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "The modern backbone experiment requires braindecode==1.5.0. "
            "Use a separate environment; do not replace the frozen 0.8.1 bundle."
        ) from error
    if version != "1.5.0":
        raise RuntimeError(
            "The modern backbone experiment is frozen to braindecode==1.5.0; "
            f"detected {version}."
        )
    return version


class ModernBackboneModel(torch.nn.Module):
    """A common feature-map adapter around the official Braindecode models."""

    def __init__(self, backbone: str, n_chans: int, n_times: int, sfreq: float):
        super().__init__()
        _require_braindecode_150()
        from braindecode.models import (
            ATCNet,
            CBraMod,
            EEGITNet,
            EEGNeX,
            EEGTCNet,
            FBMSNet,
            SignalJEPA_PreLocal,
        )
        try:
            from braindecode.models import EEGConformer
        except ImportError:
            try:
                from braindecode.models.eegconformer import EEGConformer
            except ImportError as error:
                raise RuntimeError(
                    "Braindecode 1.5.0 must expose the official EEGConformer model"
                ) from error

        self.backbone = str(backbone)
        self.n_chans = int(n_chans)
        self.n_times = int(n_times)
        self.sfreq = float(sfreq)
        input_window_seconds = float(n_times) / float(sfreq)
        self.cbramod_input_times = int(n_times)

        self.uses_auxiliary_loss = self.backbone == "msvtnet"
        if self.backbone == "eegnet":
            from .eegnet_compat import build_eegnet_v4
            network = build_eegnet_v4(n_chans,n_times,sfreq)
        elif self.backbone == "msvtnet":
            # Bundled Braindecode-style adaptation, checked against the
            # author's pinned source; no dependency on an old BD 0.8.1 runtime.
            from .msvtnet import MSVTNet
            network = MSVTNet(n_chans=n_chans,n_outputs=2,n_times=n_times,sfreq=sfreq,
                n_filters_list=(9,9,9,9),conv1_kernels_size=(15,31,63,125),
                conv2_kernel_size=15,depth_multiplier=2,pool1_size=8,pool2_size=7,
                drop_prob=0.3,num_heads=8,ffn_expansion_factor=1,
                att_drop_prob=0.5,num_layers=2,return_features=False)
        elif self.backbone == "fbmsnet":
            network = FBMSNet(
                n_chans=n_chans,
                n_outputs=2,
                n_times=n_times,
                sfreq=sfreq,
                n_bands=9,
                n_filters_spat=36,
                temporal_layer="LogVarLayer",
                n_dim=3,
                stride_factor=4,
                dilatability=8,
                kernels_weights=(15, 31, 63, 125),
                verbose=False,
            )
        elif self.backbone == "atcnet":
            network = ATCNet(
                n_chans=n_chans,
                n_outputs=2,
                n_times=n_times,
                input_window_seconds=input_window_seconds,
                sfreq=sfreq,
                conv_block_n_filters=16,
                conv_block_depth_mult=2,
                conv_block_kernel_length_1=64,
                conv_block_kernel_length_2=16,
                conv_block_pool_size_1=8,
                conv_block_pool_size_2=7,
                n_windows=5,
                head_dim=8,
                num_heads=2,
                att_drop_prob=0.5,
                tcn_depth=2,
                tcn_kernel_size=4,
                tcn_drop_prob=0.3,
                concat=False,
            )
        elif self.backbone == "eegconformer":
            # EEG-Conformer is the official Song et al. convolutional
            # transformer exposed by Braindecode.  The adapter below only
            # changes the feature boundary; patch embedding, all transformer
            # blocks, the official FC block and the original classifier remain
            # the upstream implementation.
            # Braindecode 1.5.0 changed the names of the transformer-depth
            # and attention-head arguments relative to the older API.  Keep
            # the registered architecture when the corresponding names are
            # available, while filtering the constructor arguments against
            # the installed official class signature.
            conformer_kwargs = {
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
            }
            conformer_signature = inspect.signature(EEGConformer).parameters
            for name in ("num_layers", "att_depth", "n_layers", "depth"):
                if name in conformer_signature:
                    conformer_kwargs[name] = 6
                    break
            else:
                raise RuntimeError("Official EEGConformer has no recognized transformer-depth argument")
            for name in ("att_heads", "n_heads", "num_heads"):
                if name in conformer_signature:
                    conformer_kwargs[name] = 10
                    break
            else:
                raise RuntimeError("Official EEGConformer has no recognized attention-head argument")
            missing = set(conformer_kwargs) - set(conformer_signature)
            if missing:
                raise RuntimeError(f"Cannot preserve registered EEGConformer arguments: {sorted(missing)}")
            network = EEGConformer(
                **{
                    name: value
                    for name, value in conformer_kwargs.items()
                    if name in conformer_signature
                }
            )
        elif self.backbone == "eegnex":
            network = EEGNeX(
                n_chans=n_chans,
                n_outputs=2,
                n_times=n_times,
                sfreq=sfreq,
                input_window_seconds=input_window_seconds,
                kernel_block_1_2=64,
                kernel_block_4=16,
                dilation_block_4=2,
                avg_pool_block4=4,
                kernel_block_5=16,
                dilation_block_5=4,
                avg_pool_block5=8,
            )
        elif self.backbone == "eegitnet":
            network = EEGITNet(
                n_chans=n_chans,
                n_outputs=2,
                n_times=n_times,
                sfreq=sfreq,
                input_window_seconds=input_window_seconds,
                n_filters_time=2,
                kernel_length=16,
                pool_kernel=4,
                tcn_in_channel=14,
                tcn_kernel_size=4,
                tcn_padding=3,
                drop_prob=0.4,
            )
        elif self.backbone == "eegtcnet":
            network = EEGTCNet(
                n_chans=n_chans,
                n_outputs=2,
                n_times=n_times,
                sfreq=sfreq,
                input_window_seconds=input_window_seconds,
                kern_length=64,
                filters=12,
                depth=2,
                kernel_size=4,
            )
        elif self.backbone == "signaljepa":
            # PreLocal is the classification variant whose official feature
            # boundary is already [B, spatial_filters, temporal_tokens].  It
            # avoids introducing a synthetic channel-location table for the
            # current 64-channel FIF files.  No external checkpoint is used.
            network = SignalJEPA_PreLocal(
                n_chans=n_chans,
                n_outputs=2,
                n_times=n_times,
                sfreq=sfreq,
                input_window_seconds=input_window_seconds,
                n_spat_filters=4,
            )
        elif self.backbone == "cbramod":
            # CBraMod's official spectral branch is fixed to 101 rFFT bins,
            # which corresponds to its 200-sample patch size.  The present
            # four-second windows contain 640 samples, so the adapter applies
            # deterministic right zero-padding to 800 samples (four patches)
            # before entering the unchanged official encoder.
            self.cbramod_input_times = int(math.ceil(n_times / 200) * 200)
            network = CBraMod(
                n_chans=n_chans,
                n_outputs=2,
                n_times=self.cbramod_input_times,
                sfreq=sfreq,
                input_window_seconds=float(self.cbramod_input_times) / float(sfreq),
                patch_size=200,
                nhead=4,
                return_encoder_output=False,
            )
        else:
            raise ValueError(f"Unknown modern backbone {backbone!r}")

        self.network = network
        self._torch = torch
        self.feature_channels = None
        self.feature_tokens = None
        self.cbramod_head = None
        self._infer_feature_geometry()
        if self.backbone == "cbramod":
            self.cbramod_head = torch.nn.Linear(
                int(self.feature_channels) * int(self.feature_tokens), 2
            )

    def _infer_feature_geometry(self) -> None:
        self.network.eval()
        with self._torch.inference_mode():
            dummy = self._torch.zeros(2, self.n_chans, self.n_times)
            features = self.forward_features(dummy)
        if features.ndim != 3:
            raise RuntimeError(
                f"{self.backbone} feature adapter must return [B,C,T], got {tuple(features.shape)}"
            )
        self.feature_channels = int(features.shape[1])
        self.feature_tokens = int(features.shape[2])

    def _fbmsnet_features(self, x):
        net = self.network
        batch = x.shape[0]
        value = net.spectral_filtering(x)
        value = net.mix_conv(value)
        value = net.spatial_conv(value)
        value = net.padding_layer(value)
        value = value.view(batch, net.out_channels_spatial, net.stride_factor, -1)
        value = net.temporal_layer(value)
        if value.ndim != 4 or value.shape[-1] != 1:
            raise RuntimeError(f"Unexpected FBMSNet feature shape {tuple(value.shape)}")
        return value.squeeze(-1)

    def _atcnet_features(self, x):
        net = self.network
        value = x.unsqueeze(1).permute(0, 1, 3, 2)
        value = net.conv_block(value)
        value = value.view(x.shape[0], net.F2, net.Tc)
        windows = []
        for index, (attention, tcn) in enumerate(
            zip(net.attention_blocks, net.temporal_conv_nets)
        ):
            window = value[..., index : index + net.Tw]
            attended = attention(window)
            windows.append(tcn(attended))
        # Treat the window-specific temporal feature maps as independent
        # feature groups, rather than collapsing them to the last causal step.
        return self._torch.cat(windows, dim=1)

    def _eegnex_features(self, x):
        net = self.network
        value = net.block_1(x)
        value = net.block_2(value)
        value = net.block_3(value)
        value = net.block_4(value)
        modules = list(net.block_5.children())
        for module in modules[:-1]:  # omit the official Flatten layer
            value = module(value)
        if value.ndim != 4 or value.shape[2] != 1:
            raise RuntimeError(f"Unexpected EEGNeX feature shape {tuple(value.shape)}")
        return value.squeeze(2)

    def _eegconformer_features(self, x):
        net = self.network
        value = net.patch_embedding(x.unsqueeze(1))
        value = net.transformer(value)
        if value.ndim != 3:
            raise RuntimeError(
                f"Unexpected EEGConformer transformer shape {tuple(value.shape)}"
            )
        # Official EEG-Conformer emits [B, tokens, embedding]; the common
        # transfer boundary is [B, feature_channels, feature_tokens].
        return value.transpose(1, 2)

    def _eegitnet_features(self, x):
        net = self.network
        value = net.input_preprocess(x)
        value = net.inception_block(value)
        value = net.pooling(value)
        value = net.TC_block1(value)
        value = net.TC_block2(value)
        value = net.TC_block3(value)
        value = net.TC_block4(value)
        value = net.dim_reduction(value)
        if value.ndim != 4 or value.shape[2] != 1:
            raise RuntimeError(f"Unexpected EEGITNet feature shape {tuple(value.shape)}")
        return value.squeeze(2)

    def _eegtcnet_features(self, x):
        net = self.network
        value = net.arrange_dim_input(x)
        value = net.eegnet_tc(value)
        value = net.arrange_dim_eegnet(value)
        value = net.tcn_block(value)
        if value.ndim != 3:
            raise RuntimeError(f"Unexpected EEGTCNet feature shape {tuple(value.shape)}")
        return value.transpose(1, 2)

    def _signaljepa_features(self, x):
        output = self.network(x, return_features=True)
        value = output["features"] if isinstance(output, dict) else output
        if value.ndim != 3:
            raise RuntimeError(f"Unexpected SignalJEPA feature shape {tuple(value.shape)}")
        return value

    def _cbramod_features(self, x):
        if x.shape[-1] < self.cbramod_input_times:
            x = self._torch.nn.functional.pad(
                x, (0, self.cbramod_input_times - x.shape[-1])
            )
        elif x.shape[-1] != self.cbramod_input_times:
            raise ValueError(
                f"CBraMod adapter expected {self.cbramod_input_times} input samples, got {x.shape[-1]}"
            )
        output = self.network(x, return_features=True)
        value = output["features"] if isinstance(output, dict) else output
        if value.ndim != 4:
            raise RuntimeError(
                "CBraMod is expected to expose [B,channels,patches,embedding], "
                f"got {tuple(value.shape)}"
            )
        # The official encoder has already mixed the electrode axis with
        # criss-cross attention.  Pooling that axis gives a compact
        # [embedding, temporal_patch] map for SACRE-Cal instead of creating a
        # 64x replicated LDA bank.
        value = value.mean(dim=1)
        return value.transpose(1, 2)

    def _msvtnet_components(self, x, auxiliary=False):
        net=self.network
        parts=[block(net.ensure_dim(x)) for block in net.mstsconv]
        features=net.transformer(self._torch.cat(parts,dim=2)).unsqueeze(-1)
        if not auxiliary:
            return features
        branches=[head(part) for head,part in zip(net.branch_head,parts)]
        return features,net.final_layer(features[:,:,0]),branches

    def forward_features_with_aux(self, x):
        if not self.uses_auxiliary_loss:
            raise ValueError('Auxiliary supervision is registered only for MSVTNet')
        return self._msvtnet_components(x,auxiliary=True)

    def forward_features(self, x):
        if self.backbone == "eegnet":
            value=x
            for name,module in self.network.named_children():
                if name=="final_layer": break
                value=module(value)
            return value.squeeze(2)
        if self.backbone == "msvtnet":
            return self._msvtnet_components(x)
        if self.backbone == "fbmsnet":
            return self._fbmsnet_features(x)
        if self.backbone == "atcnet":
            return self._atcnet_features(x)
        if self.backbone == "eegnex":
            return self._eegnex_features(x)
        if self.backbone == "eegconformer":
            return self._eegconformer_features(x)
        if self.backbone == "eegitnet":
            return self._eegitnet_features(x)
        if self.backbone == "eegtcnet":
            return self._eegtcnet_features(x)
        if self.backbone == "signaljepa":
            return self._signaljepa_features(x)
        if self.backbone == "cbramod":
            return self._cbramod_features(x)
        raise AssertionError(self.backbone)

    def classify_features(self, features):
        net = self.network
        if self.backbone == "eegnet":
            return net.final_layer(features.unsqueeze(2))
        if self.backbone == "msvtnet":
            if tuple(features.shape[1:]) != (72,1):
                raise ValueError('MSVTNet feature boundary must remain CLS [B,72,1]')
            return net.final_layer(features[:,:,0])
        if self.backbone == "atcnet":
            if features.shape[1] != net.F2 * net.n_windows:
                raise ValueError("ATCNet feature channel count does not match n_windows")
            chunks = features.split(net.F2, dim=1)
            last_features = [chunk[..., -1] for chunk in chunks]
            if net.concat:
                return net.final_layer[0](self._torch.cat(last_features, dim=1))
            logits = [layer(value) for layer, value in zip(net.final_layer, last_features)]
            return self._torch.stack(logits, dim=0).mean(dim=0)
        if self.backbone == "eegtcnet":
            return net.final_layer(features[..., -1])
        if self.backbone == "eegconformer":
            expected = (int(self.feature_channels), int(self.feature_tokens))
            if tuple(features.shape[1:]) != expected:
                raise ValueError(
                    "EEGConformer feature geometry mismatch: "
                    f"expected [batch,{expected[0]},{expected[1]}], got {tuple(features.shape)}"
                )
            return net.final_layer(net.fc(features.transpose(1, 2)))
        if self.backbone == "cbramod":
            if self.cbramod_head is None:
                raise RuntimeError("CBraMod adapter head was not initialized")
            return self.cbramod_head(features.flatten(start_dim=1))
        return net.final_layer(features.flatten(start_dim=1))

    def forward(self, x):
        return self.classify_features(self.forward_features(x))

    def architecture_metadata(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "implementation": ("EEGNetv4 0.8.1 compatible graph; modern training protocol" if self.backbone=="eegnet" else "bundled MSVTNet Braindecode-style adaptation; author c3fa7fd parity; full auxiliary supervision"
                               if self.backbone == "msvtnet" else "braindecode==1.5.0 official model with pre-classifier feature adapter"),
            "parameter_count": int(sum(p.numel() for p in self.parameters())),
            "feature_channels": int(self.feature_channels),
            "feature_tokens": int(self.feature_tokens),
            "n_chans": self.n_chans,
            "n_times": self.n_times,
            "sfreq": self.sfreq,
            "feature_boundary": "last official representation before final classifier; no outer-test data",
            "cbramod_patch_size": 200 if self.backbone == "cbramod" else None,
            "cbramod_zero_pad_samples": (
                int(self.cbramod_input_times - self.n_times)
                if self.backbone == "cbramod" else None
            ),
            "cbramod_channel_adapter": (
                "mean_over_electrode_axis_then_trainable_linear_head"
                if self.backbone == "cbramod" else None
            ),
            "signaljepa_variant": "SignalJEPA_PreLocal" if self.backbone == "signaljepa" else None,
        }


def build_modern_model(backbone: str, n_chans: int, n_times: int, sfreq: float) -> ModernBackboneModel:
    return ModernBackboneModel(backbone, n_chans, n_times, sfreq)


def _state_cpu(model) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _as_tensor(value: np.ndarray, device, dtype):
    import torch

    return torch.as_tensor(value, dtype=dtype, device=device)


def _freeze_batch_norm_running_stats(model) -> None:
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def _validation_loss(model, x, y, device, batch_size: int) -> tuple[float, float]:
    import torch

    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    with torch.inference_mode():
        for start in range(0, len(y), max(1, int(batch_size))):
            xb = _as_tensor(x[start : start + batch_size], device, torch.float32)
            yb = _as_tensor(y[start : start + batch_size], device, torch.long)
            logits = model(xb)
            total_loss += float(criterion(logits, yb))
            total_correct += int((logits.argmax(dim=1) == yb).sum())
    return total_loss / max(1, len(y)), total_correct / max(1, len(y))


def _epoch_target(model, x, y, device, optimizer, batch_size: int, rng) -> tuple[float, float]:
    import torch

    model.train()
    criterion = torch.nn.CrossEntropyLoss()
    order = rng.permutation(len(y))
    total_loss = 0.0
    total_correct = 0
    seen = 0
    for start in range(0, len(order), max(1, int(batch_size))):
        index = order[start : start + batch_size]
        xb = _as_tensor(x[index], device, torch.float32)
        yb = _as_tensor(y[index], device, torch.long)
        optimizer.zero_grad(set_to_none=True)
        if getattr(model, 'uses_auxiliary_loss', False):
            from .paper_supervision import forward_supervised, classification_loss
            _,logits,branches=forward_supervised(model,xb)
            loss=classification_loss(logits,branches,yb,criterion)
        else:
            logits = model(xb)
            loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(index)
        total_correct += int((logits.detach().argmax(dim=1) == yb).sum())
        seen += len(index)
    return total_loss / max(1, seen), total_correct / max(1, seen)


def _epoch_joint_or_coral(
    model,
    x_me,
    y_me,
    x_mi,
    y_mi,
    device,
    optimizer,
    batch_size: int,
    rng,
    coral_weight: float = 0.0,
    source_weight: float = 0.5,
) -> dict[str, float]:
    import torch

    model.train()
    criterion = torch.nn.CrossEntropyLoss()
    target_order = rng.permutation(len(y_mi))
    source_order = rng.permutation(len(y_me))
    cursor = 0
    sums = {"target_loss": 0.0, "source_loss": 0.0, "coral_loss": 0.0, "total_loss": 0.0}
    seen = 0
    for start in range(0, len(target_order), max(1, int(batch_size))):
        ti = target_order[start : start + batch_size]
        count = len(ti)
        if count < 2 and coral_weight > 0 and len(target_order) > 2:
            continue
        if cursor + count > len(source_order):
            source_order = rng.permutation(len(y_me))
            cursor = 0
        si = source_order[cursor : cursor + count]
        cursor += count
        xb = _as_tensor(np.concatenate([x_me[si], x_mi[ti]], axis=0), device, torch.float32)
        yb = _as_tensor(np.concatenate([y_me[si], y_mi[ti]], axis=0), device, torch.long)
        optimizer.zero_grad(set_to_none=True)
        from .paper_supervision import forward_supervised, classification_loss
        features,logits,branches=forward_supervised(model,xb)
        source_features, target_features = features[:count], features[count:]
        source_logits, target_logits = logits[:count], logits[count:]
        source_loss = classification_loss(source_logits,[v[:count] for v in branches],yb[:count],criterion)
        target_loss = classification_loss(target_logits,[v[count:] for v in branches],yb[count:],criterion)
        adaptation = coral_loss(
            source_features.flatten(start_dim=1), target_features.flatten(start_dim=1)
        ) if coral_weight > 0 else target_loss.new_zeros(())
        total = target_loss + float(source_weight) * source_loss + float(coral_weight) * adaptation
        total.backward()
        optimizer.step()
        sums["target_loss"] += float(target_loss.detach()) * count
        sums["source_loss"] += float(source_loss.detach()) * count
        sums["coral_loss"] += float(adaptation.detach()) * count
        sums["total_loss"] += float(total.detach()) * count
        seen += count
    divisor = max(1, seen)
    return {key: value / divisor for key, value in sums.items()}


@dataclass
class TrainingOutcome:
    state_dict: dict[str, Any]
    best_epoch: int
    best_validation_loss: float
    history: list[dict[str, float]]


def train_with_validation(
    backbone: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    seed: int,
    requested_device: str,
    *,
    initial_state: dict[str, Any] | None = None,
    objective: str = "target",
    x_me: np.ndarray | None = None,
    y_me: np.ndarray | None = None,
    coral_weight: float = 0.0,
) -> TrainingOutcome:
    import torch

    seed_everything(seed)
    device = _device(requested_device)
    model = build_modern_model(backbone, x_fit.shape[1], x_fit.shape[2], sfreq)
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    model.to(device)
    if x_me is None or y_me is None:
        x_me = x_fit
        y_me = y_fit
    training = config["deep_training"]
    if objective == "target":
        lr = float(training["finetune_learning_rate"] if initial_state is not None else training["learning_rate"])
    else:
        lr = float(training["learning_rate"] if initial_state is None else training["finetune_learning_rate"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(training["weight_decay"]))
    batch_size = int(training["batch_size"])
    rng = np.random.default_rng(seed)
    best_state = _state_cpu(model)
    best_loss = float("inf")
    best_epoch = 1
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, int(training["max_epochs"]) + 1):
        if initial_state is not None:
            _freeze_batch_norm_running_stats(model)
        if objective == "target":
            fit_loss, fit_accuracy = _epoch_target(model, x_fit, y_fit, device, optimizer, batch_size, rng)
            train_row = {"fit_loss": fit_loss, "fit_accuracy": fit_accuracy}
        else:
            train_row = _epoch_joint_or_coral(
                model,
                x_me,
                y_me,
                x_fit,
                y_fit,
                device,
                optimizer,
                batch_size,
                rng,
                coral_weight=coral_weight if objective == "coral" else 0.0,
                source_weight=float(config["domain_adaptation"]["source_classification_weight"]),
            )
        validation_loss, validation_accuracy = _validation_loss(
            model, x_validation, y_validation, device, batch_size
        )
        row = {"epoch": float(epoch), **train_row, "validation_loss": validation_loss, "validation_accuracy": validation_accuracy}
        history.append(row)
        if validation_loss < best_loss - float(training["min_delta"]):
            best_loss = validation_loss
            best_epoch = epoch
            best_state = _state_cpu(model)
            stale = 0
        else:
            stale += 1
        if stale >= int(training["patience"]):
            break
    return TrainingOutcome(best_state, best_epoch, best_loss, history)


def refit_fixed_epochs(
    backbone: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    seed: int,
    requested_device: str,
    epochs: int,
    *,
    initial_state: dict[str, Any] | None = None,
    objective: str = "target",
    x_me: np.ndarray | None = None,
    y_me: np.ndarray | None = None,
    coral_weight: float = 0.0,
) -> dict[str, Any]:
    import torch

    seed_everything(seed)
    device = _device(requested_device)
    model = build_modern_model(backbone, x_train.shape[1], x_train.shape[2], sfreq)
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    model.to(device)
    if x_me is None or y_me is None:
        x_me = x_train
        y_me = y_train
    training = config["deep_training"]
    lr = float(training["finetune_learning_rate"] if initial_state is not None else training["learning_rate"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(training["weight_decay"]))
    rng = np.random.default_rng(seed)
    for _ in range(max(1, int(epochs))):
        if initial_state is not None:
            _freeze_batch_norm_running_stats(model)
        if objective == "target":
            _epoch_target(model, x_train, y_train, device, optimizer, int(training["batch_size"]), rng)
        else:
            _epoch_joint_or_coral(
                model,
                x_me,
                y_me,
                x_train,
                y_train,
                device,
                optimizer,
                int(training["batch_size"]),
                rng,
                coral_weight=coral_weight if objective == "coral" else 0.0,
                source_weight=float(config["domain_adaptation"]["source_classification_weight"]),
            )
    return _state_cpu(model)


def _extract_features(model, x: np.ndarray, device, batch_size: int) -> np.ndarray:
    import torch

    model.network.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), max(1, int(batch_size))):
            batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            features = model.forward_features(batch)
            if features.ndim != 3:
                raise RuntimeError(f"Expected [trial, feature_channel, token], got {tuple(features.shape)}")
            outputs.append(features.detach().cpu().numpy().astype(np.float64, copy=False))
    return np.concatenate(outputs, axis=0)


def _decision_score(model, features: np.ndarray) -> np.ndarray:
    score = np.asarray(model.decision_function(features), dtype=np.float64)
    if score.ndim > 1:
        score = score[:, 1] - score[:, 0]
    return score


def _softmax_binary(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    values = np.column_stack([-score, score])
    values -= values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=1, keepdims=True)


def predict_sacre_cal(
    source: np.ndarray,
    y_source: np.ndarray,
    target: np.ndarray,
    y_target: np.ndarray,
    selected: np.ndarray,
    test: np.ndarray,
    reliability_power: float = 2.0,
    variant: str = "full",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply SACRE-Cal to a generic feature map, with controlled ablations."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    valid_variants = {
        "full",
        "no_mean_alignment",
        "no_score_scaling",
        "equal_channel_weighting",
        "global_feature_classifier",
    }
    if variant not in valid_variants:
        raise ValueError(
            f"Unknown SACRE-Cal variant {variant!r}; expected one of {sorted(valid_variants)}"
        )

    selected = np.asarray(selected, dtype=np.int64)
    test = np.asarray(test, dtype=np.int64)
    if len(selected) == 0 or np.unique(y_target[selected]).size != 2:
        raise ValueError("SACRE-Cal calibration subset must contain both classes")
    source_mean = source.mean(axis=0)
    target_mean = target[selected].mean(axis=0)
    if variant == "no_mean_alignment":
        aligned_selected = target[selected]
        aligned_test = target[test]
    else:
        aligned_selected = target[selected] - target_mean + source_mean
        aligned_test = target[test] - target_mean + source_mean

    if variant == "global_feature_classifier":
        classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        classifier.fit(
            np.concatenate(
                [source.reshape(len(source), -1), aligned_selected.reshape(len(aligned_selected), -1)],
                axis=0,
            ),
            np.concatenate([y_source, y_target[selected]], axis=0),
        )
        calibration_score = _decision_score(
            classifier, aligned_selected.reshape(len(aligned_selected), -1)
        )
        test_score = _decision_score(classifier, aligned_test.reshape(len(aligned_test), -1))
        scale = max(float(np.std(calibration_score)), 1e-6)
        probabilities = _softmax_binary(test_score / scale)
        return probabilities, {
            "feature_channels": int(source.shape[1]),
            "feature_tokens": int(source.shape[2]),
            "calibration_trials": int(len(selected)),
            "reliability_weight_power": float(reliability_power),
            "reliability_weight_min": 1.0,
            "reliability_weight_max": 1.0,
            "reliability_weight_sum": 1.0,
            "sacre_variant": variant,
            "components": {
                "mean_alignment": True,
                "per_channel_classifier": False,
                "score_scaling": True,
                "reliability_weighting": False,
            },
        }

    channel_scores: list[np.ndarray] = []
    separations: list[float] = []
    for channel in range(source.shape[1]):
        source_channel = source[:, channel, :]
        selected_channel = aligned_selected[:, channel, :]
        test_channel = aligned_test[:, channel, :]
        classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        classifier.fit(
            np.concatenate([source_channel, selected_channel], axis=0),
            np.concatenate([y_source, y_target[selected]], axis=0),
        )
        test_score = _decision_score(classifier, test_channel)
        calibration_score = _decision_score(classifier, selected_channel)
        scale = (
            1.0
            if variant == "no_score_scaling"
            else max(float(np.std(calibration_score)), 1e-6)
        )
        test_score = test_score / scale
        calibration_score = calibration_score / scale
        means = [float(calibration_score[y_target[selected] == label].mean()) for label in (0, 1)]
        channel_scores.append(test_score)
        separations.append(abs(means[0] - means[1]))
    separation = np.asarray(separations, dtype=np.float64)
    separation = separation / max(float(separation.mean()), 1e-6)
    weights = (
        np.ones_like(separation)
        if variant == "equal_channel_weighting"
        else np.power(np.clip(separation, 0.05, 5.0), float(reliability_power))
    )
    scores = np.asarray(channel_scores, dtype=np.float64)
    ensemble_score = np.average(scores, axis=0, weights=weights)
    return _softmax_binary(ensemble_score), {
        "feature_channels": int(source.shape[1]),
        "feature_tokens": int(source.shape[2]),
        "calibration_trials": int(len(selected)),
        "reliability_weight_power": float(reliability_power),
        "reliability_weight_min": float(weights.min()),
        "reliability_weight_max": float(weights.max()),
        "reliability_weight_sum": float(weights.sum()),
        "sacre_variant": variant,
        "components": {
            "mean_alignment": variant != "no_mean_alignment",
            "per_channel_classifier": True,
            "score_scaling": variant != "no_score_scaling",
            "reliability_weighting": variant != "equal_channel_weighting",
        },
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_paths(config: dict[str, Any], backbone: str, subject: str) -> tuple[Path, Path]:
    root = Path(config["artifact_root"])
    stem = root / "me_pretraining" / backbone / subject
    return stem.with_suffix(".pt"), stem.with_suffix(".json")


def get_me_pretrained_state(
    config: dict[str, Any],
    subject: str,
    backbone: str,
    x_me: np.ndarray,
    y_me: np.ndarray,
    sfreq: float,
    requested_device: str,
    force: bool = False,
) -> tuple[dict[str, Any], ChannelStandardizer, dict[str, Any]]:
    import torch

    checkpoint_path, metadata_path = _checkpoint_paths(config, backbone, subject)
    fingerprint = str(config.get("_config_fingerprint", "unsealed"))
    data_digest = hashlib.sha256(np.ascontiguousarray(x_me, dtype="<f4").tobytes()).hexdigest()
    if checkpoint_path.is_file() and metadata_path.is_file() and not force:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("data_sha256") == data_digest
            and metadata.get("backbone") == backbone
            and metadata.get("config_fingerprint") == fingerprint
        ):
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and {"state_dict", "normalizer"} <= set(payload):
                return payload["state_dict"], ChannelStandardizer.from_dict(payload["normalizer"]), metadata

    epsilon = float(config.get("normalization", {}).get("epsilon", 1e-6))
    standardizer = ChannelStandardizer.fit(x_me, epsilon)
    x_source = standardizer.transform(x_me)
    seed = derive_seed(int(config["split_seed"]), subject, fold=91)
    fit, validation = train_validation_indices(
        np.arange(len(y_me), dtype=np.int64),
        y_me,
        validation_fraction=float(config["validation_fraction"]),
        seed=seed,
    )
    outcome = train_with_validation(
        backbone,
        x_source[fit],
        y_me[fit],
        x_source[validation],
        y_me[validation],
        sfreq,
        config,
        seed,
        requested_device,
    )
    state = refit_fixed_epochs(
        backbone,
        x_source,
        y_me,
        sfreq,
        config,
        seed,
        requested_device,
        outcome.best_epoch,
    )
    metadata = {
        "backbone": backbone,
        "subject": subject,
        "data_sha256": data_digest,
        "config_fingerprint": fingerprint,
        "fit_trials": int(len(fit)),
        "validation_trials": int(len(validation)),
        "selected_epochs": int(outcome.best_epoch),
        "best_validation_loss": float(outcome.best_validation_loss),
        "normalization": standardizer.to_dict(),
        "architecture": build_modern_model(backbone, x_me.shape[1], x_me.shape[2], sfreq).architecture_metadata(),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"state_dict": state, "normalizer": standardizer.to_dict()}, temporary)
    temporary.replace(checkpoint_path)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return state, standardizer, metadata


def predict_model(
    backbone: str,
    state_dict: dict[str, Any],
    x: np.ndarray,
    sfreq: float,
    requested_device: str,
    batch_size: int,
) -> np.ndarray:
    import torch

    device = _device(requested_device)
    model = build_modern_model(backbone, x.shape[1], x.shape[2], sfreq)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), max(1, int(batch_size))):
            batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            logits = model(batch)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def fit_predict_modern(
    method: str,
    x_me: np.ndarray | None,
    y_me: np.ndarray | None,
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
    *,
    me_state: dict[str, Any] | None = None,
    me_standardizer: ChannelStandardizer | None = None,
    selected_indices: np.ndarray | None = None,
    epoch_selection_folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    sacre_variant: str = "full",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit one modern-backbone method and predict one outer test fold.

    ``epoch_selection_folds`` contains indices local to ``x_mi_selected``.
    For the low-support budgets the frozen split manifest supplies three
    stratified inner folds; their median best epoch is used for the final
    refit.  The outer test fold is never passed to any selection routine.
    """
    backbone, kind = split_method(method)
    training = config["deep_training"]
    epsilon = float(config.get("normalization", {}).get("epsilon", 1e-6))

    def selection_plan(
        x_fit: np.ndarray,
        y_fit: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
        standardizer: ChannelStandardizer | None,
    ) -> list[dict[str, Any]]:
        if epoch_selection_folds:
            plan: list[dict[str, Any]] = []
            for index, (fit_local, validation_local) in enumerate(epoch_selection_folds):
                fit_local = np.asarray(fit_local, dtype=np.int64)
                validation_local = np.asarray(validation_local, dtype=np.int64)
                if len(fit_local) == 0 or len(validation_local) == 0:
                    raise ValueError("Epoch-selection folds must be non-empty")
                if set(fit_local.tolist()) & set(validation_local.tolist()):
                    raise ValueError("Epoch-selection fit and validation indices overlap")
                expected = set(range(len(y_mi_selected)))
                if set(fit_local.tolist()) | set(validation_local.tolist()) != expected:
                    raise ValueError("Epoch-selection fold does not partition selected MI")
                fold_standardizer = standardizer or ChannelStandardizer.fit(
                    x_mi_selected[fit_local], epsilon
                )
                plan.append(
                    {
                        "fold": index,
                        "x_fit": fold_standardizer.transform(x_mi_selected[fit_local]),
                        "y_fit": y_mi_selected[fit_local],
                        "x_validation": fold_standardizer.transform(
                            x_mi_selected[validation_local]
                        ),
                        "y_validation": y_mi_selected[validation_local],
                        "standardizer": fold_standardizer,
                    }
                )
            return plan
        return [
            {
                "fold": 0,
                "x_fit": x_fit,
                "y_fit": y_fit,
                "x_validation": x_validation,
                "y_validation": y_validation,
                "standardizer": standardizer,
            }
        ]

    def summarize_selection(outcomes: list[TrainingOutcome]) -> tuple[int, float]:
        if not outcomes:
            raise ValueError("No epoch-selection outcomes were produced")
        epochs = [int(item.best_epoch) for item in outcomes]
        selected_epochs = max(1, int(np.floor(float(np.median(epochs)) + 0.5)))
        validation_loss = float(np.mean([item.best_validation_loss for item in outcomes]))
        return selected_epochs, validation_loss

    if kind == "mi_only":
        selection_standardizer = ChannelStandardizer.fit(x_mi_fit, epsilon)
        plan = selection_plan(
            selection_standardizer.transform(x_mi_fit),
            y_mi_fit,
            selection_standardizer.transform(x_mi_validation),
            y_mi_validation,
            None,
        )
        outcomes = [
            train_with_validation(
                backbone,
                item["x_fit"],
                item["y_fit"],
                item["x_validation"],
                item["y_validation"],
                sfreq,
                config,
                seed + 1009 * (int(item["fold"]) + 1),
                requested_device,
            )
            for item in plan
        ]
        selected_epochs, best_validation_loss = summarize_selection(outcomes)
        final_standardizer = ChannelStandardizer.fit(x_mi_selected, epsilon)
        x_selected = final_standardizer.transform(x_mi_selected)
        x_test = final_standardizer.transform(x_mi_test)
        state = refit_fixed_epochs(
            backbone, x_selected, y_mi_selected, sfreq,
            config, seed, requested_device, selected_epochs,
        )
        probabilities = predict_model(backbone, state, x_test, sfreq, requested_device, int(training["batch_size"]))
        return probabilities, {
            "kind": kind,
            "selected_epochs": selected_epochs,
            "best_validation_loss": best_validation_loss,
            "epoch_selection": {
                "mode": "stratified_kfold" if epoch_selection_folds else "holdout",
                "aggregation": "median_best_epoch" if epoch_selection_folds else "single_holdout_best_epoch",
                "folds": [
                    {
                        "fold": int(item["fold"]),
                        "fit_trials": int(len(item["y_fit"])),
                        "validation_trials": int(len(item["y_validation"])),
                        "selected_epochs": int(outcome.best_epoch),
                        "best_validation_loss": float(outcome.best_validation_loss),
                    }
                    for item, outcome in zip(plan, outcomes)
                ],
            },
            "normalization_fit_scope": "MI calibration fit trials for selection; all selected MI trials for final refit",
            "me_used": False,
            "outer_test_used_for_selection": False,
        }

    if x_me is None or y_me is None or me_standardizer is None:
        raise ValueError(f"{method} requires ME source data and an ME-fitted standardizer")
    if kind in {"me_finetune", "deep_coral", "sacre_cal"} and me_state is None:
        raise ValueError(f"{method} requires a cached ME-pretrained state")
    x_me_std = me_standardizer.transform(x_me)
    x_fit_std = me_standardizer.transform(x_mi_fit)
    x_valid_std = me_standardizer.transform(x_mi_validation)
    x_selected_std = me_standardizer.transform(x_mi_selected)
    x_test_std = me_standardizer.transform(x_mi_test)

    if kind == "sacre_cal":
        model = build_modern_model(backbone, x_me.shape[1], x_me.shape[2], sfreq)
        model.load_state_dict(me_state, strict=True)
        device = _device(requested_device)
        model.to(device).eval()
        source_features = _extract_features(model, x_me_std, device, int(training["batch_size"]))
        target_features = _extract_features(model, x_selected_std, device, int(training["batch_size"]))
        test_features = _extract_features(model, x_test_std, device, int(training["batch_size"]))
        # Concatenate the unlabeled outer-test features only so the generic
        # calibration routine can address both arrays by index.  Dummy test
        # labels are never read by predict_sacre_cal.
        target_and_test = np.concatenate([target_features, test_features], axis=0)
        target_and_dummy_labels = np.concatenate(
            [y_mi_selected, np.zeros(len(test_features), dtype=np.int64)], axis=0
        )
        local_selected = np.arange(len(x_selected_std), dtype=np.int64)
        local_test = np.arange(
            len(x_selected_std), len(x_selected_std) + len(x_test_std), dtype=np.int64
        )
        probabilities, cal_meta = predict_sacre_cal(
            source_features,
            y_me,
            target_and_test,
            target_and_dummy_labels,
            local_selected,
            local_test,
            reliability_power=float(config["sacre_cal"]["reliability_power"]),
            variant=sacre_variant,
        )
        return probabilities, {
            "kind": kind,
            "me_used": True,
            "normalization_fit_scope": "all ME source trials",
            "calibration_fit_scope": "selected MI calibration trials only",
            "outer_test_used_for_selection": False,
            **cal_meta,
        }

    objective = "target" if kind == "me_finetune" else ("joint" if kind == "me_joint" else "coral")
    candidates = [0.0]
    if kind == "deep_coral":
        candidates = [
            float(value)
            for value in config["domain_adaptation"].get("coral_weight_candidates", [1.0])
        ]
    plan = selection_plan(x_fit_std, y_mi_fit, x_valid_std, y_mi_validation, me_standardizer)
    candidate_outcomes: list[dict[str, Any]] = []
    for candidate_index, coral_weight in enumerate(candidates):
        outcomes = [
            train_with_validation(
                backbone,
                item["x_fit"],
                item["y_fit"],
                item["x_validation"],
                item["y_validation"],
                sfreq,
                config,
                seed + 100_003 * candidate_index + 1009 * (int(item["fold"]) + 1),
                requested_device,
                initial_state=me_state if kind != "me_joint" else None,
                objective=objective,
                x_me=x_me_std,
                y_me=y_me,
                coral_weight=coral_weight,
            )
            for item in plan
        ]
        selected_epochs, validation_loss = summarize_selection(outcomes)
        candidate_outcomes.append(
            {
                "weight": float(coral_weight),
                "selected_epochs": selected_epochs,
                "validation_loss": validation_loss,
                "outcomes": outcomes,
            }
        )
    selected_candidate = min(
        candidate_outcomes,
        key=lambda item: (item["validation_loss"], item["weight"]),
    )
    coral_weight = float(selected_candidate["weight"])
    selected_epochs = int(selected_candidate["selected_epochs"])
    state = refit_fixed_epochs(
        backbone,
        x_selected_std,
        y_mi_selected,
        sfreq,
        config,
        seed,
        requested_device,
        selected_epochs,
        initial_state=me_state if kind != "me_joint" else None,
        objective=objective,
        x_me=x_me_std,
        y_me=y_me,
        coral_weight=coral_weight,
    )
    probabilities = predict_model(backbone, state, x_test_std, sfreq, requested_device, int(training["batch_size"]))
    return probabilities, {
        "kind": kind,
        "me_used": True,
        "selected_epochs": selected_epochs,
        "best_validation_loss": float(selected_candidate["validation_loss"]),
        "normalization_fit_scope": "all ME source trials",
        "coral_weight": coral_weight if kind == "deep_coral" else None,
        "outer_test_used_for_selection": False,
        "hyperparameter_selection": {
            "mode": "inner_validation" if kind == "deep_coral" and len(candidates) > 1 else "none",
            "metric": "target_MI_validation_cross_entropy",
            "selected_weight": coral_weight if kind == "deep_coral" else None,
            "candidates": [
                {
                    "weight": float(item["weight"]),
                    "selected_epochs": int(item["selected_epochs"]),
                    "validation_loss": float(item["validation_loss"]),
                }
                for item in candidate_outcomes
            ],
        },
        "epoch_selection": {
            "mode": "stratified_kfold" if epoch_selection_folds else "holdout",
            "aggregation": "median_best_epoch" if epoch_selection_folds else "single_holdout_best_epoch",
            "folds": [
                {
                    "fold": int(item["fold"]),
                    "fit_trials": int(len(item["y_fit"])),
                    "validation_trials": int(len(item["y_validation"])),
                    "selected_epochs": int(outcome.best_epoch),
                    "best_validation_loss": float(outcome.best_validation_loss),
                }
                for item, outcome in zip(plan, selected_candidate["outcomes"])
            ],
        },
    }
