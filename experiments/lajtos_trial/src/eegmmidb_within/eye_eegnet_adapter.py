"""Shape-only adapter for the server's exact EEGNetv4 implementation."""
import torch
from .paper_domain_transfer import build_exact_eegnet_with_features

class EyeEEGNet(torch.nn.Module):
    feature_channels=16
    feature_tokens=20
    uses_auxiliary_loss=False

    def __init__(self,n_chans,n_times,sfreq):
        super().__init__()
        self.network=build_exact_eegnet_with_features(n_chans,n_times,sfreq)
        self.n_chans=n_chans;self.n_times=n_times;self.sfreq=sfreq

    def forward_features(self,x): return self.network.forward_features(x).squeeze(2)
    def classify_features(self,f): return self.network.classify_features(f.unsqueeze(2))
    def flatten_features(self,f): return f.flatten(1)
    def forward(self,x): return self.classify_features(self.forward_features(x))
    def architecture_metadata(self):
        return dict(backbone='eegnet',implementation='server EEGNetV4Compat; shape-only feature adapter',
            n_chans=self.n_chans,n_times=self.n_times,sfreq=self.sfreq,
            F1=8,D=2,F2=16,kernel_length=64,dropout=.25,
            feature_channels=16,feature_tokens=20,
            parameter_count=sum(p.numel() for p in self.parameters()))
