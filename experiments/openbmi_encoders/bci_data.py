"""BCI IV 2a GDF preparation anchored to class cue (not trial-start fixation)."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from openbmi_task.io import save_json, digest_file

CHANNELS = ['Fz','FC3','FC1','FCz','FC2','FC4','C5','C3','C1','Cz','C2','C4','C6',
            'CP3','CP1','CPz','CP2','CP4','P1','Pz','P2','POz']
MIRROR = [0,5,4,3,2,1,12,11,10,9,8,7,6,17,16,15,14,13,20,19,18,21]
from preprocessing import RATE, SAMPLES, VERSION, clean_epochs, save_cache

def prepare_session(gdf, label_mat, out):
    import mne
    raw = mne.io.read_raw_gdf(gdf, preload=True, verbose='ERROR')
    if raw.info['sfreq'] != 250 or len(raw.ch_names) != 25:
        raise ValueError('Expected original 250-Hz 22-EEG+3-EOG GDF')
    events, event_map = mne.events_from_annotations(raw, verbose='ERROR')
    inv = {v: str(k) for k,v in event_map.items()}
    ev = [(int(s)-raw.first_samp, inv[int(c)]) for s,_,c in events]
    starts = [i for i,(_,c) in enumerate(ev) if c == '768']
    if len(starts) != 288:
        raise ValueError(f'{gdf}: expected 288 trial starts, got {len(starts)}')
    rows = []
    for j,i in enumerate(starts):
        end = starts[j+1] if j+1 < len(starts) else len(ev)
        segment = ev[i:end]
        cues = [(s,c) for s,c in segment if c in ('769','770','771','772','783')]
        if len(cues) != 1:
            raise ValueError(f'Trial {j}: expected one class cue, got {cues}')
        # Recover run boundaries from markers, then verify 48 trials/run.
        prior_runs = [s for s,c in ev[:i+1] if c == '32766']
        if not prior_runs:
            raise ValueError('Missing run boundary marker 32766; no order-only fallback')
        rows.append((cues[0][0], cues[0][1], prior_runs[-1], any(c=='1023' for _,c in segment)))
    boundaries = sorted(set(r[2] for r in rows))
    runs = np.array([boundaries.index(r[2]) for r in rows])
    if len(boundaries) != 6 or not np.all(np.bincount(runs)==48):
        raise ValueError(f'Run alignment failed: {np.bincount(runs)}')
    if any(r[1] == '783' for r in rows):
        if label_mat is None or not Path(label_mat).exists():
            raise FileNotFoundError(f'{gdf}: unknown test labels; official classlabel MAT required')
        y = np.asarray(loadmat(label_mat)['classlabel']).reshape(-1).astype(int)-1
        if len(y) != 288:
            raise ValueError('Official label count mismatch')
    else:
        y = np.array([int(r[1])-769 for r in rows])
    if not np.all(np.bincount(y, minlength=4)==72):
        raise ValueError('Expected 72 trials/class/session')
    official = np.asarray(loadmat(label_mat)["classlabel"]).ravel().astype(int)-1
    if not np.array_equal(y, official):
        raise ValueError(f"Trial labels disagree with official file {label_mat}")
    for run in range(6):
        if not np.all(np.bincount(y[runs==run], minlength=4)==12):
            raise ValueError(f'Run {run} class alignment is not 12/class')
    trials = np.empty((288,22,SAMPLES), np.float32)
    diagnostics = []
    ocular = raw.ch_names[22:]
    if ocular != ['EOG-left','EOG-central','EOG-right']:
        raise ValueError(f'Unexpected EOG montage: {ocular}')
    all_runs = [s for s,c in ev if c == '32766']
    for run, start in enumerate(boundaries):
        end = next((s for s in all_runs if s > start), raw.n_times)
        signal = raw.get_data(start=start, stop=end)
        cues = np.asarray([r[0]-start for r in rows if r[2]==start])
        # GDF uses missing-value separators between recordings. Trim outside trials only.
        finite = np.isfinite(signal).all(axis=0)
        invalid = np.flatnonzero(~finite)
        left = invalid[invalid < cues[0]-125]
        right = invalid[invalid > cues[-1]+1000]
        lo = left[-1]+1 if left.size else 0
        hi = right[0] if right.size else signal.shape[1]
        trials[runs==run], info = clean_epochs(signal[:,lo:hi], 250, CHANNELS+ocular,
                ['eeg']*22+['eog']*3, ocular, cues-lo)
        diagnostics.append(info)
    out = Path(out)
    save_cache(out, x=trials*1e6, y=y, runs=runs, unit='uV',
               ids=np.array([f'{Path(gdf).stem}_{j:03}' for j in range(288)]),
               channels=CHANNELS, mirror=MIRROR, artifact=np.array([r[3] for r in rows]),
               sfreq=RATE, preparation_version=VERSION)
    meta = dict(gdf_name=Path(gdf).name,gdf_sha256=digest_file(gdf),npz_sha256=digest_file(out),
                label_sha256=digest_file(label_mat),version=VERSION,ica_runs=diagnostics)
    save_json(out.with_suffix('.json'),meta)
    return meta


def read_bci(root,person,session,row):
    suffix = "T" if session==1 else "E"
    path = root/f"A{person:02d}{suffix}.npz"
    if digest_file(path)!=row["npz_sha256"]:
        raise ValueError(f"Checksum mismatch {path}")
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    if (data["x"].shape!=(288,22,SAMPLES) or str(data["preparation_version"])!=VERSION
            or data["sfreq"]!=RATE or str(data["unit"])!="uV" or list(data["channels"])!=CHANNELS
            or not np.array_equal(data["mirror"],MIRROR) or not np.isfinite(data["x"]).all()):
        raise ValueError(f"Incompatible cache {path}")
    return data,data["x"]


def bci_allocation(y,seed):
    rng=np.random.default_rng(seed)
    pool,query=[],[]
    for cls in range(4):
        ids=rng.permutation(np.flatnonzero(y==cls))
        if len(ids)!=72:
            raise ValueError("Expected 72 trials per class")
        pool.extend(ids[:30])
        query.extend(ids[30:50])
    return np.sort(pool),np.sort(query)
