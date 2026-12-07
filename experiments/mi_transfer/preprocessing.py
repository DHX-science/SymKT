"""Continuous recording preprocessing for all four new settings."""
import math
from pathlib import Path
import mne
import numpy as np
from scipy.signal import resample_poly

RATE = 160
SAMPLES = 640
VERSION = "continuous-160-fir05-50-ica20-baseline-v1"


def clean_epochs(data, rate, channels, types, refs, cues, scale=1.):
    """Inputs in volts. Regrid continuous data and event samples together."""
    cues = np.asarray(cues, dtype=int)
    shared = math.gcd(rate, RATE)
    length = (data.shape[1] * RATE + rate - 1) // rate
    grid = np.empty((len(channels), length), dtype=np.float64)
    for i, trace in enumerate(data):
        if not np.isfinite(trace).all():
            raise ValueError(f"Nonfinite raw signal on {channels[i]}")
        grid[i] = resample_poly(trace.astype(np.float64) * scale, RATE // shared, rate // shared)
    raw = mne.io.RawArray(grid, mne.create_info(channels, RATE, types), verbose=False)
    raw.filter(0.5, 50., picks="all", verbose=False)
    ica = mne.preprocessing.ICA(n_components=20, random_state=42, max_iter="auto", verbose=False)
    ica.fit(raw, picks="eeg", verbose=False)
    excluded, _ = ica.find_bads_eog(raw, ch_name=refs, verbose=False)
    if excluded:
        ica.exclude = excluded
        ica.apply(raw, verbose=False)
    anchors = np.rint(cues * float(RATE) / rate).astype(int)
    events = np.column_stack((anchors, np.zeros(len(cues), int), np.ones(len(cues), int)))
    ep = mne.Epochs(raw, events, event_id=1, tmin=-0.5, tmax=4.0, baseline=(None, 0),
                    picks="eeg", preload=True, verbose=False)
    if len(ep) != len(events):
        raise ValueError(f"Lost epochs at recording boundary: {ep.drop_log}")
    x = ep.get_data(copy=False)[:, :, RATE // 2:RATE // 2 + SAMPLES]
    return x.astype(np.float32), dict(ica_exclude=list(map(int, excluded)), refs=refs,
                                      iterations=int(ica.n_iter_), source_rate=rate,
                                      cue160=anchors.tolist())


def save_cache(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)

