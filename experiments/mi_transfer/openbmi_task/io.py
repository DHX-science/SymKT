import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"),
                   default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)).encode()
    ).hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                              default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n",
                    encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def code_hash():
    root = Path(__file__).parent
    return digest({p.relative_to(root).as_posix(): digest_file(p)
                   for p in sorted(root.rglob("*.py"))})


def check_indices(ids, n):
    ids = np.asarray(ids, dtype=int)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= n):
        raise ValueError("duplicate or out-of-range trial indices")
    return ids


def nested_support(y, pool, budgets, seed):
    """One deterministic per-class permutation, with nested support prefixes."""
    y = np.asarray(y, dtype=int)
    pool = np.asarray(pool, dtype=int)
    classes = np.arange(int(y.max()) + 1)
    rng = np.random.default_rng(seed)
    order = {int(k): rng.permutation(pool[y[pool] == k]) for k in classes}
    out = {}
    for budget in budgets:
        if isinstance(budget, float) and budget < 1:
            counts = {int(k): int(np.floor(len(order[int(k)]) * budget + 1e-10))
                      for k in classes}
        else:
            counts = {int(k): int(budget) for k in classes}
        if any(counts[int(k)] > len(order[int(k)]) for k in classes):
            raise ValueError(f"support budget {budget} exceeds the per-class pool")
        out[str(budget)] = np.sort(np.concatenate(
            [order[int(k)][:counts[int(k)]] for k in classes])).astype(int)
    return out

