import inspect
import importlib.metadata
import torch
from typing import Any
from .paper_supervision import classification_loss, forward_supervised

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

    def __init__(self, backbone: str, n_chans: int, n_times: int, sfreq: float, n_outputs: int):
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
            network = MSVTNet(n_chans=n_chans,n_outputs=n_outputs,n_times=n_times,sfreq=sfreq,
                n_filters_list=(9,9,9,9),conv1_kernels_size=(15,31,63,125),
                conv2_kernel_size=15,depth_multiplier=2,pool1_size=8,pool2_size=7,
                drop_prob=0.3,num_heads=8,ffn_expansion_factor=1,
                att_drop_prob=0.5,num_layers=2,return_features=False)
        elif self.backbone == "fbmsnet":
            network = FBMSNet(
                n_chans=n_chans,
                n_outputs=n_outputs,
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
                n_outputs=n_outputs,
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
                "n_outputs": n_outputs,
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
                n_outputs=n_outputs,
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
                n_outputs=n_outputs,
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
                n_outputs=n_outputs,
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
                n_outputs=n_outputs,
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
                n_outputs=n_outputs,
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

    def flatten_features(self, features):
        return features.flatten(start_dim=1)

    def training_loss(self, x, y, criterion, config):
        features, logits, branches = forward_supervised(self, x)
        return classification_loss(logits, branches, y, criterion), logits, features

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


