import re
from pathlib import Path
import numpy as np
from preprocessing import RATE,SAMPLES,VERSION

def _norm_name(name):
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def make_mirror(channels):
    """Return a documented left/right channel permutation.

    Midline channels and channels without a safe homolog remain unchanged.
    This is intentionally conservative: identity is safer than an invented
    electrode correspondence.
    """
    names = [_norm_name(c) for c in channels]
    index = {name: i for i, name in enumerate(names)}
    pairs = [
        ("FP1", "FP2"), ("AF7", "AF8"), ("AF3", "AF4"), ("AF5", "AF6"),
        ("F7", "F8"), ("F5", "F6"), ("F3", "F4"), ("F1", "F2"),
        ("FT7", "FT8"), ("FC5", "FC6"), ("FC3", "FC4"), ("FC1", "FC2"),
        ("T7", "T8"), ("C5", "C6"), ("C3", "C4"), ("C1", "C2"),
        ("TP7", "TP8"), ("CP5", "CP6"), ("CP3", "CP4"), ("CP1", "CP2"),
        ("P7", "P8"), ("P5", "P6"), ("P3", "P4"), ("P1", "P2"),
        ("PO7", "PO8"), ("PO3", "PO4"), ("O1", "O2"),
        ("A1", "A2"), ("TP9", "TP10"), ("PO9", "PO10"),
    ]
    mirror = np.arange(len(channels), dtype=int)
    for left, right in pairs:
        if left in index and right in index:
            mirror[index[left]] = index[right]
            mirror[index[right]] = index[left]
    return mirror


def load_session(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if (out["x"].shape != (100,62,SAMPLES) or out["sfreq"]!=RATE or
            str(out["preparation_version"])!=VERSION or str(out["unit"])!="uV"):
        raise ValueError(f"invalid OpenBMI cache shape: {out['x'].shape}")
    if not np.isfinite(out["x"]).all():
        raise ValueError(f"non-finite cache: {path}")
    if not np.array_equal(out["mirror"], make_mirror(out["channels"].tolist())):
        raise ValueError("mirror mapping does not match cached channel names")
    if np.bincount(out["y"], minlength=2).tolist() != [50, 50]:
        raise ValueError("OpenBMI session is not balanced 50/50")
    return out


def split_target(y, query_per_class=20, seed=4101):
    """Fixed seeded target split: 30-trial support pool and 20-trial query/class."""
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    pool, query = [], []
    for c in (0, 1):
        ids = np.flatnonzero(y == c)
        if len(ids) != 50:
            raise ValueError(f"expected 50 trials/class, got class {c}: {len(ids)}")
        ids = rng.permutation(ids)
        pool.extend(ids[:len(ids) - query_per_class])
        query.extend(ids[len(ids) - query_per_class:])
    return np.asarray(sorted(pool), int), np.asarray(sorted(query), int)

