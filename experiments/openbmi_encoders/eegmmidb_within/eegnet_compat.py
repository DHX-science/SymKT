"""Small, dependency-free EEGNetv4 compatibility implementation.

The transfer benchmark historically used Braindecode 0.8.1's EEGNetv4.  The
network itself is simple, but the public Braindecode API changed between 0.8
and 1.x.  Keeping the exact layer names and tensor shapes here lets the
benchmark run in an existing CUDA environment without changing the model or
the experimental protocol.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


class _Ensure4d(nn.Module):
    def forward(self, x):
        if x.ndim == 3:
            return x.unsqueeze(-1)
        if x.ndim == 4:
            return x
        raise ValueError(f"EEGNet expects [batch, channels, time], got {tuple(x.shape)}")


class _DimShuffle(nn.Module):
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class _Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm=1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        # This is the same constraint used by Braindecode 0.8.1 EEGNetv4.
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class _PermuteBack(nn.Module):
    def forward(self, x):
        return x.permute(0, 1, 3, 2)


class _SqueezeFinalOutput(nn.Module):
    def forward(self, x):
        x = x.squeeze()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return x


def _glorot_weight_zero_bias(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "weight") and module.weight is not None:
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                nn.init.constant_(module.weight, 1)
            else:
                nn.init.xavier_uniform_(module.weight, gain=1)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, 0)


class EEGNetV4Compat(nn.Sequential):
    """Numerically/layout-compatible EEGNetv4 used by the frozen benchmark."""

    def __init__(
        self,
        n_chans: int,
        n_outputs: int,
        n_times: int,
        *,
        final_conv_length: int | str = "auto",
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        drop_prob: float = 0.25,
    ):
        super().__init__()
        if final_conv_length != "auto":
            final_length = int(final_conv_length)
        else:
            final_length = None

        self.add_module("ensuredims", _Ensure4d())
        self.add_module("dimshuffle", _DimShuffle())
        self.add_module(
            "conv_temporal",
            nn.Conv2d(
                1,
                F1,
                (1, kernel_length),
                stride=1,
                bias=False,
                padding=(0, kernel_length // 2),
            ),
        )
        self.add_module("bnorm_temporal", nn.BatchNorm2d(F1, momentum=0.01, affine=True, eps=1e-3))
        self.add_module(
            "conv_spatial",
            _Conv2dWithConstraint(
                F1,
                F1 * D,
                (n_chans, 1),
                stride=1,
                bias=False,
                groups=F1,
                max_norm=1,
            ),
        )
        self.add_module("bnorm_1", nn.BatchNorm2d(F1 * D, momentum=0.01, affine=True, eps=1e-3))
        self.add_module("elu_1", nn.ELU())
        self.add_module("pool_1", nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)))
        self.add_module("drop_1", nn.Dropout(p=drop_prob))
        self.add_module(
            "conv_separable_depth",
            nn.Conv2d(
                F1 * D,
                F1 * D,
                (1, 16),
                stride=1,
                bias=False,
                groups=F1 * D,
                padding=(0, 8),
            ),
        )
        self.add_module(
            "conv_separable_point",
            nn.Conv2d(F1 * D, F2, (1, 1), stride=1, bias=False),
        )
        self.add_module("bnorm_2", nn.BatchNorm2d(F2, momentum=0.01, affine=True, eps=1e-3))
        self.add_module("elu_2", nn.ELU())
        self.add_module("pool_2", nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)))
        self.add_module("drop_2", nn.Dropout(p=drop_prob))

        with torch.no_grad():
            probe = torch.zeros(1, n_chans, n_times)
            for name, module in self.named_children():
                if name == "final_layer":
                    break
                probe = module(probe)
            n_virtual_chans = int(probe.shape[2])
            n_out_time = int(probe.shape[3])
        if final_length is None:
            final_length = n_out_time

        self.add_module(
            "final_layer",
            nn.Sequential(OrderedDict([
                ("conv_classifier", nn.Conv2d(F2, n_outputs, (n_virtual_chans, final_length), bias=True)),
                ("permute_back", _PermuteBack()),
                ("squeeze", _SqueezeFinalOutput()),
            ])),
        )
        _glorot_weight_zero_bias(self)


def build_eegnet_v4(n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2) -> EEGNetV4Compat:
    return EEGNetV4Compat(
        n_chans=n_chans,
        n_outputs=n_outputs,
        n_times=n_times,
        final_conv_length="auto",
        F1=8,
        D=2,
        F2=16,
        kernel_length=int(round(sfreq / 2.5)),
        drop_prob=0.25,
    )
