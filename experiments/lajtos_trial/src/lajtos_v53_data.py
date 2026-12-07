"""Data-only adapter: volts, 30 scalp channels, trial-preserving reflection."""
import hashlib
import json
from pathlib import Path

import numpy as np


def load_subject(root, subject, task):
    root = Path(root)
    protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
    if subject not in protocol['subjects'] or task not in ('ME', 'MI'):
        raise ValueError('Unknown subject or task')
    digest = hashlib.sha256((root / 'protocol.json').read_bytes()).hexdigest()
    with np.load(root / subject / f'{task}.npz', allow_pickle=False) as data:
        result = {k: data[k].copy() for k in data.files}
    if str(result['protocol_sha256']) != digest:
        raise ValueError('Protocol mismatch')
    if str(result['units']) != 'volt' or float(result['sfreq']) != 160:
        raise ValueError('Expected volts at 160 Hz')
    if result['x'].shape != (60, 30, 640) or not np.isfinite(result['x']).all():
        raise ValueError('Invalid input shape or values')
    if result['channel_names'].tolist() != protocol['channel_names']:
        raise ValueError('Channel order mismatch')
    index = result['mirror_index']
    if not np.array_equal(index, protocol['mirror_index']) or not np.array_equal(index[index], np.arange(30)):
        raise ValueError('Invalid reflection map')
    return result


def reflect_unstandardized(x, mirror_index):
    """Reflect preprocessed volt-valued EEG BEFORE ChannelStandardizer.transform."""
    index = np.asarray(mirror_index, dtype=np.int64)
    if x.ndim != 3 or x.shape[1] != 30 or index.shape != (30,):
        raise ValueError('Expected Lajtos [trial, 30, time], not EEGMMIDB 64-channel input')
    if not np.array_equal(np.sort(index), np.arange(30)) or not np.array_equal(index[index], np.arange(30)):
        raise ValueError('Reflection must be an involutive permutation')
    return x[:, index, :]


def as_trialset(root, subject, task):
    """Optional bridge to the existing project; requires its src on sys.path."""
    from eegmmidb_within.data import TrialSet
    data = load_subject(root, subject, task)
    return TrialSet(subject=subject, modality=task, x=data['x'], y=data['y'],
        runs=data['run_ids'], trial_ids=data['trial_ids'],
        ch_names=tuple(data['channel_names'].tolist()), sfreq=float(data['sfreq']))
