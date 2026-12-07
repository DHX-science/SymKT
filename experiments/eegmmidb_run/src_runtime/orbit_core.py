"""Full development run for v53 orbit multi-task kernel transfer.

This runner reuses the frozen EEGNet ME checkpoint, standardizer and exact
five-fold MI splits from ``artifacts_eegnet_sacre_cal_statistics``.  For each
subject/fraction/fold, only ME and the selected MI calibration trials are used
to fit the kernel ridge predictor.  The outer-test trials are queried only
after fitting; their labels are used only for reporting metrics.

The run is deliberately independent from all previous artifact roots and is
resumable at fold granularity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
OUT = PROJECT / "artifacts_orbit_multitask_kernel_v53_full_development_corrected"
BASELINE = PROJECT / "artifacts_eegnet_sacre_cal_statistics"
CONFIG = PROJECT / "configs" / "fusion_backbones_local.json"

for name, relative in (
    ("_MNE_FAKE_HOME_DIR", "runtime/mne"),
    ("MPLCONFIGDIR", "runtime/mpl"),
    ("NUMBA_CACHE_DIR", "runtime/numba"),
    ("TMP", "runtime/tmp"),
    ("TEMP", "runtime/tmp"),
):
    os.environ[name] = str(OUT / relative)
    Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, str(WORKSPACE / "vendor_bd081"))
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eegmmidb_within import modern_backbone_transfer as transfer  # noqa: E402
from eegmmidb_within.config import expected_subjects, load_config  # noqa: E402
from eegmmidb_within.data import load_trials  # noqa: E402
from eegmmidb_within.deep import ChannelStandardizer  # noqa: E402
from eegmmidb_within.hesd import reflection_index, validate_eegmmidb_channel_order  # noqa: E402
from eegmmidb_within.rgcpt import _build_eegnet_exact_model  # noqa: E402

METHOD = "eegnet_orbit_multitask_kernel_v53"
FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
PRIVATE_WEIGHT = 0.25
RIDGE = 1.0


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fraction_key(fraction: float) -> str:
    return f"mi_{int(round(fraction * 100)):03d}"


class ExactEEGNetAdapter(torch.nn.Module):
    def __init__(self, n_chans: int, n_times: int, sfreq: float):
        super().__init__()
        self.network = _build_eegnet_exact_model(n_chans, n_times, sfreq)

    def forward_features(self, x):
        return self.network.forward_features(x)


def load_frozen_me(subject: str, me_x: np.ndarray):
    root = BASELINE / "me_pretraining" / "eegnet"
    meta_path, checkpoint_path = root / f"{subject}.json", root / f"{subject}.pt"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(np.ascontiguousarray(me_x, dtype="<f4").tobytes()).hexdigest()
    if meta["data_sha256"] != digest or meta["backbone"] != "eegnet":
        raise RuntimeError(f"Frozen ME identity mismatch: {subject}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not {"state_dict", "normalizer"} <= payload.keys():
        raise RuntimeError(f"Unexpected ME payload: {subject}")
    if payload["normalizer"]["statistics_sha256"] != meta["normalization"]["statistics_sha256"]:
        raise RuntimeError(f"Frozen scaler mismatch: {subject}")
    return payload["state_dict"], ChannelStandardizer.from_dict(payload["normalizer"]), sha(checkpoint_path)


def orbit_features(model, x: np.ndarray, scaler, reflect: np.ndarray,
                   device: torch.device, batch_size: int):
    z = scaler.transform(x)
    original = transfer._extract_features(model, z, device, batch_size)
    mirrored = transfer._extract_features(model, scaler.transform(x[:, reflect, :]), device, batch_size)
    return original, (original - mirrored) / 2.0, (original + mirrored) / 2.0


def distance_squared(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xnorm = np.sum(x * x, axis=1)
    ynorm = np.sum(y * y, axis=1)
    return np.maximum(xnorm[:, None] + ynorm[None, :] - 2.0 * (x @ y.T), 0.0)


def source_bandwidths(source: np.ndarray) -> np.ndarray:
    if source.ndim != 3 or len(source) < 3:
        raise ValueError("Expected source [trial, channel, token]")
    result = np.empty(source.shape[1], dtype=np.float64)
    for channel in range(source.shape[1]):
        d = distance_squared(source[:, channel, :], source[:, channel, :])
        upper = d[np.triu_indices(len(source), 1)]
        result[channel] = max(float(np.median(upper)), 1e-8)
    return result


def orbit_kernels(source_odd: np.ndarray, source_even: np.ndarray,
                  target_odd: np.ndarray, target_even: np.ndarray,
                  odd_bandwidth: np.ndarray, even_bandwidth: np.ndarray):
    odd = np.concatenate([source_odd, target_odd], axis=0)
    even = np.concatenate([source_even, target_even], axis=0)
    if odd.shape != even.shape:
        raise ValueError("Orbit feature shapes differ")
    ko = np.zeros((len(odd), len(odd)), dtype=np.float64)
    ke = np.zeros_like(ko)
    for channel in range(odd.shape[1]):
        values = odd[:, channel, :]
        same = distance_squared(values, values)
        opposite = distance_squared(values, -values)
        ko += 0.5 * (
            np.exp(-same / (2.0 * odd_bandwidth[channel]))
            - np.exp(-opposite / (2.0 * odd_bandwidth[channel]))
        ) / odd.shape[1]
        values_even = even[:, channel, :]
        ke += np.exp(-distance_squared(values_even, values_even)
                     / (2.0 * even_bandwidth[channel])) / even.shape[1]
    n_source = len(source_odd)
    odd_scale = max(float(np.mean(np.diag(ko)[:n_source])), 1e-8)
    even_scale = max(float(np.mean(np.diag(ke)[:n_source])), 1e-8)
    ko, ke = ko / odd_scale, ke / even_scale
    if not np.all(np.isfinite(ko)) or not np.all(np.isfinite(ke)):
        raise RuntimeError("Nonfinite orbit kernel")
    return ko, ke


def multitask_scores(ko: np.ndarray, ke: np.ndarray, n_source: int,
                     source_y: np.ndarray, target_y: np.ndarray,
                     support: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Fit on source + selected target support, then score outer-test query."""
    support = np.asarray(support, dtype=np.int64)
    query = np.asarray(query, dtype=np.int64)
    if np.intersect1d(support, query).size:
        raise ValueError("Support/query overlap")
    if set(np.unique(target_y[support]).tolist()) != {0, 1}:
        raise ValueError("Selected MI support must contain both classes")
    source_ids = np.arange(n_source, dtype=np.int64)
    target_ids = n_source + support
    query_ids = n_source + query
    train_ids = np.concatenate([source_ids, target_ids])
    domain_train = np.concatenate([
        np.zeros(n_source, dtype=np.int8),
        np.ones(len(support), dtype=np.int8),
    ])
    shared_train = ko[np.ix_(train_ids, train_ids)]
    private_train = ke[np.ix_(train_ids, train_ids)] * (
        domain_train[:, None] == domain_train[None, :]
    )
    kernel_train = shared_train + PRIVATE_WEIGHT * private_train
    shared_query = ko[np.ix_(query_ids, train_ids)]
    private_query = np.zeros_like(shared_query)
    private_query[:, n_source:] = ke[np.ix_(query_ids, target_ids)]
    kernel_query = shared_query + PRIVATE_WEIGHT * private_query
    y = np.concatenate([
        2 * np.asarray(source_y, dtype=np.int64) - 1,
        2 * np.asarray(target_y[support], dtype=np.int64) - 1,
    ]).astype(np.float64)
    matrix = kernel_train + RIDGE * np.eye(len(train_ids))
    # Match the frozen v53 training-inner algorithm exactly: its target-support
    # leave-one-out residual intercept is part of the decision score.
    inverse = np.linalg.inv(matrix)
    alpha = inverse @ y
    diagonal = np.diag(inverse)[n_source:]
    if np.min(diagonal) <= 0.0:
        raise RuntimeError("Nonpositive LOO precision diagonal")
    loo_residual = alpha[n_source:] / diagonal
    intercept = float(np.mean(loo_residual))
    scores = kernel_query @ alpha + intercept
    if scores.shape != (len(query),) or not np.all(np.isfinite(scores)):
        raise RuntimeError("Invalid v53 prediction")
    return scores


def write_fold(output: Path, frame: pd.DataFrame, metadata: dict):
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = output.with_suffix(".csv.tmp")
    json_tmp = output.with_suffix(".json.tmp")
    frame.to_csv(csv_tmp, index=False, encoding="utf-8-sig")
    csv_tmp.replace(output)
    json_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    json_tmp.replace(output.with_suffix(".json"))


def run_subject(subject: str, fractions: tuple[float, ...], config: dict,
                device: torch.device, script_hash: str) -> list[dict]:
    me, mi = load_trials(config, subject, "ME"), load_trials(config, subject, "MI")
    validate_eegmmidb_channel_order(me.ch_names)
    validate_eegmmidb_channel_order(mi.ch_names)
    split_path = BASELINE / "splits" / f"{subject}.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if (split["protocol_version"] != config["protocol_version"]
            or split["trial_ids"] != mi.trial_ids.tolist()
            or split["labels"] != mi.y.tolist()):
        raise RuntimeError(f"MI/split identity mismatch: {subject}")
    state, scaler, checkpoint_hash = load_frozen_me(subject, me.x)
    model = ExactEEGNetAdapter(me.x.shape[1], me.x.shape[2], me.sfreq)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    batch_size = int(config["deep_training"]["batch_size"])
    reflect = np.asarray(reflection_index(), dtype=np.int64)
    if not np.array_equal(reflect[reflect], np.arange(len(reflect))):
        raise RuntimeError("Reflection is not involutive")
    source, source_odd, source_even = orbit_features(model, me.x, scaler, reflect, device, batch_size)
    target, target_odd, target_even = orbit_features(model, mi.x, scaler, reflect, device, batch_size)
    del source
    odd_bandwidth = source_bandwidths(source_odd)
    even_bandwidth = source_bandwidths(source_even)
    rows = []
    for fraction in fractions:
        key = fraction_key(fraction)
        for item in split["folds"]:
            fold = int(item["fold"])
            output = OUT / "predictions" / METHOD / subject / key / f"fold_{fold}.csv"
            meta_path = output.with_suffix(".json")
            if output.is_file() and meta_path.is_file():
                rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
                continue
            selected = np.asarray(item["calibration"][key]["selected"], dtype=np.int64)
            test = np.asarray(item["outer_test"], dtype=np.int64)
            if np.intersect1d(selected, test).size:
                raise RuntimeError(f"Selected/test overlap: {subject}/{key}/{fold}")
            target_all = np.concatenate([target_odd[selected], target_odd[test]], axis=0)
            even_all = np.concatenate([target_even[selected], target_even[test]], axis=0)
            ko, ke = orbit_kernels(
                source_odd, source_even, target_all, even_all,
                odd_bandwidth, even_bandwidth,
            )
            local_support = np.arange(len(selected), dtype=np.int64)
            local_query = np.arange(len(selected), len(selected) + len(test), dtype=np.int64)
            target_labels = np.concatenate([
                mi.y[selected].astype(np.int64),
                np.zeros(len(test), dtype=np.int64),
            ])
            started = time.perf_counter()
            scores = multitask_scores(
                ko, ke, len(me.y), me.y, target_labels,
                local_support, local_query,
            )
            elapsed = time.perf_counter() - started
            # Store the actual selected IDs after prediction; no test label enters fit.
            y_true = mi.y[test].astype(np.int64)
            y_pred = (scores >= 0.0).astype(np.int64)
            frame = pd.DataFrame({
                "method": METHOD,
                "subject": subject,
                "mi_fraction": float(fraction),
                "fold": fold,
                "trial_id": mi.trial_ids[test].astype(str),
                "run": mi.runs[test].astype(str),
                "y_true": y_true,
                "y_pred": y_pred,
                "score": scores,
            })
            metadata = {
                "method": METHOD,
                "development": True,
                "confirmatory_claims_allowed": False,
                "subject": subject,
                "fraction": float(fraction),
                "fold": fold,
                "protocol_version": config["protocol_version"],
                "selected_trial_ids": mi.trial_ids[selected].tolist(),
                "outer_test_trial_ids": mi.trial_ids[test].tolist(),
                "checkpoint_sha256": checkpoint_hash,
                "split_sha256": sha(split_path),
                "script_sha256": script_hash,
                "outer_test_labels_used_for_fitting": False,
                "outer_test_features_used_for_statistics": False,
                "private_weight": PRIVATE_WEIGHT,
                "ridge": RIDGE,
                "n_selected": int(len(selected)),
                "n_outer_test": int(len(test)),
                "accuracy": float(np.mean(y_pred == y_true)),
                "elapsed_seconds": float(elapsed),
                "device": str(device),
            }
            write_fold(output, frame, metadata)
            rows.append(metadata)
            print(
                f"{subject} {key} fold={fold} accuracy={metadata['accuracy']:.4f}",
                flush=True,
            )
    del model
    return rows


def rebuild_summary():
    metas = []
    root = OUT / "predictions" / METHOD
    if root.is_dir():
        for path in root.rglob("*.json"):
            if path.name.endswith(".json"):
                try:
                    metas.append(json.loads(path.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    pass
    if not metas:
        return
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(metas)
    group = frame.groupby("fraction", as_index=False).agg(
        completed_folds=("fold", "count"),
        n_subjects=("subject", "nunique"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
    )
    group["accuracy_std"] = group["accuracy_std"].fillna(0.0)
    group.to_csv(OUT / "results" / "group_summary.csv", index=False, encoding="utf-8-sig")
    subject = frame.groupby(["subject", "fraction"], as_index=False).agg(
        completed_folds=("fold", "count"), accuracy=("accuracy", "mean")
    )
    subject.to_csv(OUT / "results" / "subject_metrics.csv", index=False, encoding="utf-8-sig")
    status = {
        "method": METHOD,
        "completed_folds": int(len(frame)),
        "total_folds": int(104 * len(FRACTIONS) * 5),
        "progress_percent": float(100.0 * len(frame) / (104 * len(FRACTIONS) * 5)),
        "group_summary": group.to_dict(orient="records"),
        "confirmatory_claims_allowed": False,
    }
    (OUT / "results" / "status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--fractions", type=float, nargs="+", default=list(FRACTIONS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("CUDA GPU required")
    fractions = tuple(float(x) for x in args.fractions)
    if len(set(fractions)) != len(fractions) or not set(fractions) <= set(FRACTIONS):
        raise ValueError(f"Fractions must be distinct members of {FRACTIONS}")
    config = load_config(CONFIG)
    subjects = expected_subjects(config)
    if args.subjects:
        requested = {str(x).upper() for x in args.subjects}
        if not requested <= set(subjects):
            raise ValueError(f"Unknown/excluded subjects: {sorted(requested - set(subjects))}")
        subjects = [x for x in subjects if x in requested]
    script_hash = sha(Path(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    total = len(subjects) * len(fractions) * 5
    completed_before = len(list((OUT / "predictions" / METHOD).rglob("*.json"))) if (OUT / "predictions" / METHOD).is_dir() else 0
    print(json.dumps({
        "method": METHOD, "subjects": len(subjects), "fractions": fractions,
        "total_folds": total, "completed_before": completed_before,
        "device": str(device), "output": str(OUT),
        "confirmatory_claims_allowed": False,
    }, ensure_ascii=False), flush=True)
    for index, subject in enumerate(subjects, 1):
        print(f"[{index}/{len(subjects)}] loading {subject}", flush=True)
        run_subject(subject, fractions, config, device, script_hash)
        rebuild_summary()
        completed = len(list((OUT / "predictions" / METHOD).rglob("*.json")))
        print(f"[{index}/{len(subjects)}] {subject} done; progress={completed}/{total} ({100*completed/total:.2f}%)", flush=True)
    rebuild_summary()
    print("v53 full development run completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
