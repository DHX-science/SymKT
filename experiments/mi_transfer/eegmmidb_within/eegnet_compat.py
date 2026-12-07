"""EEGNet architecture from the MSVTNet comparison study."""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


class _EEGInput(nn.Module):
    def forward(self, x):
        if x.ndim == 4 and x.shape[-1] == 1:
            x = x.squeeze(-1)
        if x.ndim != 3:
            raise ValueError(f"Expected [batch, channels, samples], got {tuple(x.shape)}")
        return x.unsqueeze(1)


class _Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm=1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        # This is the same constraint used by Braindecode 0.8.1 EEGNetv4.
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class MSVTStudyEEGNet(nn.Sequential):
    """EEGNet used in MSVTNet (dpeeg 6085816), with a logits/feature interface.

    A full-width final convolution is exactly a dense layer on flattened features.
    The existing training loop applies cross entropy directly to the logits.
    """
    def __init__(self, channels, samples, classes, dropout):
        super().__init__(OrderedDict([
            ("eeg_input", _EEGInput()),
            ("conv_temporal", nn.Conv2d(1, 8, (1, 63), padding=(0, 31), bias=False)),
            ("bnorm_temporal", nn.BatchNorm2d(8)),
            ("conv_spatial", _Conv2dWithConstraint(8, 16, (channels, 1), groups=8, bias=False)),
            ("bnorm_1", nn.BatchNorm2d(16)),
            ("elu_1", nn.ELU()),
            ("pool_1", nn.AvgPool2d((1, 8))),
            ("drop_1", nn.Dropout(dropout)),
            ("conv_separable_depth", nn.Conv2d(16, 16, (1, 15), padding=(0, 7), groups=16, bias=False)),
            ("conv_separable_point", nn.Conv2d(16, 16, 1, bias=False)),
            ("bnorm_2", nn.BatchNorm2d(16)),
            ("elu_2", nn.ELU()),
            ("pool_2", nn.AvgPool2d((1, 16))),
            ("drop_2", nn.Dropout(dropout)),
        ]))
        # Match the author's construction-time probe (including the initial BN buffers).
        with torch.no_grad():
            probe = self(torch.randn(1, channels, samples))
        self.add_module("final_layer", nn.Sequential(OrderedDict([
            ("conv_classifier", nn.Conv2d(16, classes, probe.shape[-2:])),
            ("flatten", nn.Flatten(1)),
        ])))


def build_eegnet_v4(n_chans, n_times, sfreq, n_outputs=2):
    from .backbone_choice import eegnet_dropout
    return MSVTStudyEEGNet(n_chans, n_times, n_outputs, eegnet_dropout.get())
