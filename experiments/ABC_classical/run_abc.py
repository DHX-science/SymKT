"""Run fixed-support classical ME-to-MI comparisons for manuscript settings A, B, C."""
import argparse
import hashlib
import json
import os
import platform
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from filelock import FileLock
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from classical import Classical
from fif_reader import TrialSet, load_trials

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / "protocol.json").read_text())
METHODS = ("fbcsp_lda", "ts_lr", "ea_ts_lr", "rpa_ts_lr", "fbcsp_source", "ts_source")
PRIMARY = METHODS[:4]
SOURCE_RUNS = ["R03", "R07", "R11"]
TARGET_RUNS = ["R04", "R08", "R12"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    return {
        "files": {name: sha(HERE / name) for name in
                  ("run_abc.py", "classical.py", "fif_reader.py", "protocol.json")},
        "python": platform.python_version(),
        "packages": {pkg: version(pkg) for pkg in ("pyriemann", "numpy", "scipy", "scikit-learn", "mne")},
        "seed": 2101,
    }


def write_json(path, result):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(result, handle, allow_nan=False, separators=(",", ":"))
        except Exception:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def load_pair(root, setting, person, entry):
    for name, digest in entry["files"].items():
        if sha(root / name) != digest:
            raise ValueError(f"Input differs from manuscript archive: {root / name}")
    if setting == "C":
        def load(modality):
            with np.load(root / person / f"{modality}.npz", allow_pickle=False) as z:
                if z["units"].item() != "volt":
                    raise ValueError("Expected Lajtos epochs in volts")
                return TrialSet(person, modality, z["x"], z["y"], z["run_ids"], z["trial_ids"],
                                tuple(z["channel_names"]), float(z["sfreq"]))
    else:
        config = dict(data_root=root, runs=dict(ME=SOURCE_RUNS, MI=TARGET_RUNS),
                      sampling_rate=160, input_interval_seconds=[0, 4], input_samples=640,
                      event_labels={"T1": 0, "T2": 1})
        def load(modality):
            return load_trials(config, person, modality)
    me, mi = load("ME"), load("MI")
    if (me.ch_names != mi.ch_names or mi.trial_ids.tolist() != entry["ids"]
            or mi.y.tolist() != entry["labels"] or mi.runs.tolist() != entry["runs"]):
        raise ValueError(f"{person}: channel or target trial identity mismatch")
    for data in (me, mi):
        if data.sfreq != 160 or data.x.shape[-1] != 640 or not np.isfinite(data.x).all():
            raise ValueError(f"{person}: invalid four-second epoch")
    return me, mi


def make_model(me, mi):
    wide_me, wide_mi = (np.asarray(d.x, dtype=np.float64) * 1e6 for d in (me, mi))
    sos = butter(4, [8, 30], fs=160, btype="bandpass", output="sos")
    def band(x):
        return sosfiltfilt(sos, x, axis=-1, padtype="odd", padlen=80)
    domains = np.repeat("source", len(me.y))
    return Classical(band(wide_me), me.y, wide_me, band(wide_mi), wide_mi, domains, 2101)


def cell_path(output, setting, person, fold, budget):
    return output / setting / person / f"fold_{fold}_budget_{budget}.json"


def check_cell(cell, entry, fold, budget, setting, person, stamp=None):
    ids = entry["ids"]
    query = fold["query"]
    support = fold["support"][budget]
    if (cell["setting"] != setting or cell["subject"] != person or cell["fold"] != fold["fold"]
            or cell["budget"] != int(budget) or cell["query_ids"] != [ids[j] for j in query]
            or cell["support_ids"] != [ids[j] for j in support]
            or cell["truth"] != [entry["labels"][j] for j in query]
            or set(cell["scores"]) != set(METHODS)
            or (stamp is not None and cell["identity"] != stamp)):
        raise ValueError("Cell identity, methods or split mismatch")
    for values in cell["scores"].values():
        if np.shape(values) != (len(query),) or not np.isfinite(values).all():
            raise ValueError("Invalid signed scores")


def run(args):
    stamp = identity()
    os.environ.setdefault("EEGMMIDB_DISABLE_NUMBA", "0")
    for setting in args.settings:
        root = args.lajtos if setting == "C" else args.eegmmidb
        if root is None:
            raise ValueError(f"Pass the input data directory for setting {setting}")
        cohort = CATALOG[setting]
        subjects = args.subjects or list(cohort)
        if set(subjects) - cohort.keys():
            raise ValueError(f"Invalid participant for setting {setting}")
        for person in subjects:
            entry = cohort[person]
            model = None
            counts = [0, 0]
            for fold in entry["folds"]:
                for budget, support in fold["support"].items():
                    path = cell_path(args.output, setting, person, fold["fold"], budget)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with FileLock(str(path) + ".lock"):
                        if path.exists():
                            check_cell(json.loads(path.read_text()), entry, fold, budget, setting, person, stamp)
                            counts[1] += 1
                            continue
                        if model is None:
                            me, mi = load_pair(root, setting, person, entry)
                            model = make_model(me, mi)
                        query = fold["query"]
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            scores = model.evaluate(support, mi.y[support], query)
                        result = dict(setting=setting, subject=person, fold=fold["fold"], budget=int(budget),
                                      identity=stamp, support_ids=mi.trial_ids[support].tolist(),
                                      query_ids=mi.trial_ids[query].tolist(), truth=mi.y[query].tolist(),
                                      scores={k: v.tolist() for k, v in scores.items()},
                                      warnings=sorted({str(w.message) for w in caught}))
                        check_cell(result, entry, fold, budget, setting, person, stamp)
                        write_json(path, result)
                        counts[0] += 1
            print(f"{setting} {person}: {counts[0]} computed, {counts[1]} resumed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", choices=list(CATALOG), nargs="+", default=list(CATALOG))
    parser.add_argument("--subjects", nargs="+", help="Optional participant IDs for the selected setting(s)")
    parser.add_argument("--eegmmidb", type=Path, help="Directory containing ME and MI FIF subdirectories")
    parser.add_argument("--lajtos", type=Path, help="Directory containing P001/ME.npz etc.")
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
