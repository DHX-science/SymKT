"""Server runner for the frozen EEGNet odd reference and complete V34 method.

The runner keeps the established EEGNet protocol fixed and makes only the
method/output roots configurable.  It never fits on outer-test labels or
outer-test-derived statistics.  Each fold is written atomically and can be
resumed safely.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
SRC = PACKAGE / "src"
RUNTIME = PACKAGE / "runtime"
sys.path.insert(0, str(PACKAGE / "src_runtime"))
sys.path.insert(0, str(SRC))
os.environ.setdefault("EEGMMIDB_DISABLE_NUMBA", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(RUNTIME / "mpl"))
os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(RUNTIME / "mne"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(RUNTIME / "numba"))
os.environ.setdefault("TMP", str(RUNTIME / "tmp"))
os.environ.setdefault("TEMP", str(RUNTIME / "tmp"))
for _path in (RUNTIME / "mpl", RUNTIME / "mne", RUNTIME / "numba", RUNTIME / "tmp"):
    _path.mkdir(parents=True, exist_ok=True)

import pandas as pd  # noqa: E402
import torch  # noqa: E402

import orbit_core as core  # noqa: E402
from eegmmidb_within import private_even_confidence_residual_v34 as v34  # noqa: E402
from eegmmidb_within.config import expected_subjects  # noqa: E402
from eegmmidb_within.data import load_trials  # noqa: E402
from eegmmidb_within.deep import ChannelStandardizer  # noqa: E402
from eegmmidb_within.hesd import validate_eegmmidb_channel_order  # noqa: E402
from eegmmidb_within.metrics import classification_metrics, holm_adjust  # noqa: E402


FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
METHOD_ODD = "eegnet_v53_A2_odd_only_reference"
METHOD_V34 = "eegnet_v53_private_even_v34"
METHODS = (METHOD_ODD, METHOD_V34)
PROTOCOL_VERSION = "1.0.0-modern-backbones-sacre-cal-development"
TOTAL_SUBJECTS = 104
OUTER_FOLDS = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def fraction_key(value: float) -> str:
    return f"mi_{int(round(float(value) * 100)):03d}"


def parse_subjects(values: list[str] | None, config: dict[str, Any]) -> list[str]:
    registered = expected_subjects(config)
    if not values:
        return registered
    selected: set[str] = set()
    for raw in values:
        token = str(raw).upper()
        if "-" in token:
            first, last = token.split("-", 1)
            selected.update(
                f"S{i:03d}"
                for i in range(int(first.removeprefix("S")), int(last.removeprefix("S")) + 1)
            )
        else:
            selected.add(f"S{int(token.removeprefix('S')):03d}")
    unknown = selected - set(registered)
    if unknown:
        raise ValueError(f"Unknown or excluded subjects: {sorted(unknown)}")
    return [subject for subject in registered if subject in selected]


def split_path_candidates(root: Path, subject: str) -> list[Path]:
    return [
        root / "splits" / f"{subject}.json",
        root / "reference" / "splits" / f"{subject}.json",
        root / "reference" / "historical_splits" / f"{subject}.json",
    ]


def find_split(root: Path, subject: str) -> Path:
    for path in split_path_candidates(root, subject):
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No split found for {subject}; checked: "
        + ", ".join(str(p) for p in split_path_candidates(root, subject))
    )


def checkpoint_candidates(root: Path, subject: str) -> list[tuple[Path, Path]]:
    return [
        (root / f"{subject}.pt", root / f"{subject}.json"),
        (root / "me_pretraining" / "eegnet" / f"{subject}.pt", root / "me_pretraining" / "eegnet" / f"{subject}.json"),
        (root / "me_checkpoints" / "eegnet" / subject / f"{subject}.pt", root / "me_checkpoints" / "eegnet" / subject / f"{subject}.json"),
        (root / "new_me" / "eegnet" / subject / f"{subject}.pt", root / "new_me" / "eegnet" / subject / f"{subject}.json"),
        (root / "eegnet" / subject / f"{subject}.pt", root / "eegnet" / subject / f"{subject}.json"),
    ]


def find_checkpoint(root: Path, subject: str) -> tuple[Path, Path | None]:
    for checkpoint, metadata in checkpoint_candidates(root, subject):
        if checkpoint.is_file():
            return checkpoint, metadata if metadata.is_file() else None
    raise FileNotFoundError(
        f"No EEGNet ME checkpoint found for {subject}; checked: "
        + ", ".join(str(p) for p, _ in checkpoint_candidates(root, subject))
    )


def normalizer_from_payload(payload: dict[str, Any], metadata: dict[str, Any] | None) -> ChannelStandardizer:
    candidate = payload.get("normalizer")
    if candidate is None and metadata:
        candidate = metadata.get("normalization")
        if isinstance(candidate, dict) and isinstance(candidate.get("final"), dict):
            candidate = candidate["final"]
    if not isinstance(candidate, dict):
        raise RuntimeError("Checkpoint has no train_channel_standardization metadata")
    return ChannelStandardizer.from_dict(candidate)


def load_frozen_checkpoint(root: Path, subject: str, me_x: np.ndarray) -> tuple[dict[str, Any], ChannelStandardizer, str]:
    checkpoint_path, metadata_path = find_checkpoint(root, subject)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path else None
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        state = payload["state_dict"]
        normalizer = normalizer_from_payload(payload, metadata)
    elif isinstance(payload, dict) and isinstance(payload.get("model_state_dict"), dict):
        state = payload["model_state_dict"]
        normalizer = normalizer_from_payload(payload, metadata)
    elif isinstance(payload, dict) and all(torch.is_tensor(value) for value in payload.values()):
        state = payload
        normalizer = normalizer_from_payload({}, metadata)
    else:
        raise RuntimeError(f"Unsupported EEGNet checkpoint payload: {checkpoint_path}")
    if metadata and metadata.get("data_sha256"):
        digest = hashlib.sha256(np.ascontiguousarray(me_x, dtype="<f4").tobytes()).hexdigest()
        if metadata["data_sha256"] != digest:
            raise RuntimeError(f"ME checkpoint/data identity mismatch: {subject}")
    state = {
        (key if str(key).startswith("network.") else f"network.{key}"): value
        for key, value in state.items()
    }
    return state, normalizer, sha256_file(checkpoint_path)


def load_protocol(config_path: Path, data_root: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["data_root"] = str(data_root)
    if config.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError(f"Unexpected protocol_version: {config.get('protocol_version')!r}")
    if config.get("runs", {}).get("ME") != ["R03", "R07", "R11"]:
        raise RuntimeError("ME runs drifted from R03/R07/R11")
    if config.get("runs", {}).get("MI") != ["R04", "R08", "R12"]:
        raise RuntimeError("MI runs drifted from R04/R08/R12")
    if int(config.get("sampling_rate")) != 160 or int(config.get("input_samples")) != 640:
        raise RuntimeError("Sampling protocol drifted from 160 Hz / 640 samples")
    if int(config.get("outer_folds")) != OUTER_FOLDS:
        raise RuntimeError("Outer fold count drifted from 5")
    return config


def validate_split(split: dict[str, Any], config: dict[str, Any], mi: Any, subject: str) -> None:
    if split.get("protocol_version") != config["protocol_version"]:
        raise RuntimeError(f"Split protocol mismatch: {subject}")
    if split.get("trial_ids") != mi.trial_ids.tolist() or split.get("labels") != mi.y.tolist():
        raise RuntimeError(f"MI/split identity mismatch: {subject}")
    if len(split.get("folds", [])) != OUTER_FOLDS:
        raise RuntimeError(f"Expected five outer folds: {subject}")


def fold_output(output_root: Path, method: str, subject: str, fraction: float, fold: int) -> Path:
    return output_root / "predictions" / method / subject / fraction_key(fraction) / f"fold_{fold}.csv"


def fold_complete(output_root: Path, subject: str, fraction: float, fold: int, script_hash: str) -> bool:
    paths = [fold_output(output_root, method, subject, fraction, fold) for method in METHODS]
    metas = [path.with_suffix(".json") for path in paths]
    if not all(path.is_file() and meta.is_file() for path, meta in zip(paths, metas)):
        return False
    try:
        return all(json.loads(meta.read_text(encoding="utf-8")).get("script_sha256") == script_hash for meta in metas)
    except json.JSONDecodeError:
        return False


def write_fold(path: Path, frame: pd.DataFrame, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(csv_tmp, index=False, encoding="utf-8-sig")
    csv_tmp.replace(path)
    write_json(path.with_suffix(".json"), metadata)


def run_subject(subject: str, config: dict[str, Any], baseline_root: Path, checkpoint_root: Path,
                output_root: Path, fractions: tuple[float, ...], folds: tuple[int, ...],
                device: torch.device, script_hash: str) -> None:
    me = load_trials(config, subject, "ME")
    mi = load_trials(config, subject, "MI")
    validate_eegmmidb_channel_order(me.ch_names)
    validate_eegmmidb_channel_order(mi.ch_names)
    split_file = find_split(baseline_root, subject)
    split = json.loads(split_file.read_text(encoding="utf-8"))
    validate_split(split, config, mi, subject)
    state, scaler, checkpoint_hash = load_frozen_checkpoint(checkpoint_root, subject, me.x)
    model = core.ExactEEGNetAdapter(me.x.shape[1], me.x.shape[2], me.sfreq)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    reflect = np.asarray(core.reflection_index(), dtype=np.int64)
    if not np.array_equal(reflect[reflect], np.arange(len(reflect))):
        raise RuntimeError("Reflection mapping is not involutive")
    batch_size = int(config["deep_training"]["batch_size"])
    _, source_odd, source_even = core.orbit_features(model, me.x, scaler, reflect, device, batch_size)
    _, target_odd, target_even = core.orbit_features(model, mi.x, scaler, reflect, device, batch_size)
    del model
    odd_bw = core.source_bandwidths(source_odd)
    even_bw = core.source_bandwidths(source_even)
    zero_private = np.zeros((1, 1), dtype=np.float64)
    for fraction in fractions:
        key = fraction_key(fraction)
        for item in split["folds"]:
            fold = int(item["fold"])
            if fold not in folds:
                continue
            if fold_complete(output_root, subject, fraction, fold, script_hash):
                continue
            selected = np.asarray(item["calibration"][key]["selected"], dtype=np.int64)
            test = np.asarray(item["outer_test"], dtype=np.int64)
            if np.intersect1d(selected, test).size:
                raise RuntimeError(f"Selected/test overlap: {subject}/{key}/{fold}")
            target_odd_fold = np.concatenate([target_odd[selected], target_odd[test]], axis=0)
            target_even_fold = np.concatenate([target_even[selected], target_even[test]], axis=0)
            ko, ke = core.orbit_kernels(source_odd, source_even, target_odd_fold, target_even_fold, odd_bw, even_bw)
            n_source = len(me.y)
            support = np.arange(len(selected), dtype=np.int64)
            query = np.arange(len(selected), len(selected) + len(test), dtype=np.int64)
            target_labels = np.concatenate([mi.y[selected], np.zeros(len(test), dtype=np.int64)])
            start = time.perf_counter()
            odd_scores = core.multitask_scores(ko, np.zeros_like(ke), n_source, me.y, target_labels, support, query)
            v34_scores, returned_odd, even_scores, meta_v34 = v34.predict(
                ko, ke, n_source, me.y, mi.y[selected], len(selected), len(test)
            )
            elapsed = time.perf_counter() - start
            if not np.allclose(odd_scores, returned_odd, rtol=1e-7, atol=1e-9):
                raise RuntimeError("Odd reference and V34 odd component diverged")
            y_true = mi.y[test].astype(np.int64)
            for method, scores in ((METHOD_ODD, odd_scores), (METHOD_V34, v34_scores)):
                y_pred = (scores >= 0.0).astype(np.int64)
                metrics = classification_metrics(y_true, y_pred, scores)
                frame = pd.DataFrame({
                    "method": method, "subject": subject, "mi_fraction": float(fraction), "fold": fold,
                    "trial_id": mi.trial_ids[test].astype(str), "run": mi.runs[test].astype(str),
                    "y_true": y_true, "y_pred": y_pred, "score": scores,
                })
                metadata = {
                    "method": method, "subject": subject, "mi_fraction": float(fraction), "fold": fold,
                    "protocol_version": config["protocol_version"], "selected_trial_ids": mi.trial_ids[selected].tolist(),
                    "outer_test_trial_ids": mi.trial_ids[test].tolist(), "selected_count": int(len(selected)),
                    "outer_test_count": int(len(test)), "checkpoint_sha256": checkpoint_hash,
                    "split_sha256": sha256_file(split_file), "script_sha256": script_hash,
                    "outer_test_labels_used_for_fitting": False, "outer_test_features_used_for_statistics": False,
                    "shared_odd_kernel_unchanged": True, "method_role": "reference" if method == METHOD_ODD else "complete_v34",
                    "v34_metadata": meta_v34 if method == METHOD_V34 else {"method": "shared_odd_only_reference"},
                    "odd_query_scores": np.asarray(returned_odd if method == METHOD_V34 else odd_scores).tolist(),
                    "even_residual_scores": np.asarray(even_scores if method == METHOD_V34 else np.zeros_like(odd_scores)).tolist(),
                    "elapsed_seconds": float(elapsed), "device": str(device), **metrics,
                }
                write_fold(fold_output(output_root, method, subject, fraction, fold), frame, metadata)
            print(f"{subject} {key} fold={fold} v34_gate={meta_v34['query_gate_fraction']:.3f}", flush=True)


def collect_records(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        root = output_root / "predictions" / method
        if not root.is_dir():
            continue
        for path in root.rglob("fold_*.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if path.with_suffix(".csv").is_file() and row.get("method") == method:
                rows.append(row)
    return rows


def bootstrap_ci(values: np.ndarray, seed: int = 20261102, n_boot: int = 10000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), float(values.mean())
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def summarize(output_root: Path) -> None:
    records = collect_records(output_root)
    results = output_root / "results"
    results.mkdir(parents=True, exist_ok=True)
    status = {
        "method_family": "eegnet_odd_reference_plus_private_even_v34",
        "completed_fold_outputs": len(records),
        "total_fold_outputs": TOTAL_SUBJECTS * len(FRACTIONS) * OUTER_FOLDS * len(METHODS),
        "completed_experiment_folds": len(records) // len(METHODS),
        "total_experiment_folds": TOTAL_SUBJECTS * len(FRACTIONS) * OUTER_FOLDS,
        "progress_percent": 100.0 * (len(records) // len(METHODS)) / (TOTAL_SUBJECTS * len(FRACTIONS) * OUTER_FOLDS),
        "confirmatory_claims_allowed": False,
    }
    if not records:
        write_json(results / "status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        return
    fold = pd.DataFrame(records)
    fold.to_csv(results / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    metric_cols = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "roc_auc"]
    subject = fold.groupby(["method", "subject", "mi_fraction"], as_index=False)[metric_cols].mean()
    subject.to_csv(results / "subject_metrics.csv", index=False, encoding="utf-8-sig")
    summary = subject.groupby(["method", "mi_fraction"], as_index=False)[metric_cols].agg(["mean", "std"])
    summary.columns = ["_".join(col).strip("_") if isinstance(col, tuple) else col for col in summary.columns]
    summary.to_csv(results / "group_summary.csv", index=False, encoding="utf-8-sig")
    paired_rows: list[dict[str, Any]] = []
    from scipy.stats import wilcoxon
    for fraction in FRACTIONS:
        pivot = subject[subject["mi_fraction"] == fraction].pivot(index="subject", columns="method", values="accuracy").dropna()
        if pivot.empty:
            continue
        diff = (pivot[ METHOD_V34] - pivot[METHOD_ODD]).to_numpy(dtype=float)
        nonzero = diff[diff != 0]
        if len(nonzero) == 0:
            stat, p_value = 0.0, 1.0
        else:
            test = wilcoxon(diff, zero_method="wilcox", alternative="greater", method="auto")
            stat, p_value = float(test.statistic), float(test.pvalue)
        low, high = bootstrap_ci(diff, seed=20261102 + int(round(fraction * 100)))
        paired_rows.append({
            "mi_fraction": fraction, "n_subjects": int(len(diff)), "v34_minus_odd_mean_pp": float(diff.mean() * 100),
            "v34_minus_odd_median_pp": float(np.median(diff) * 100), "better_subjects": int(np.sum(diff > 0)),
            "worse_subjects": int(np.sum(diff < 0)), "ties": int(np.sum(diff == 0)),
            "wilcoxon_statistic": stat, "p_raw_one_sided": p_value,
            "bootstrap_ci95_low_pp": low * 100, "bootstrap_ci95_high_pp": high * 100,
        })
    paired = pd.DataFrame(paired_rows)
    if not paired.empty:
        paired["p_holm_across_fractions"] = holm_adjust(paired["p_raw_one_sided"].to_numpy(dtype=float))
    paired.to_csv(results / "paired_v34_vs_odd.csv", index=False, encoding="utf-8-sig")
    status["group_summary"] = summary.to_dict(orient="records")
    status["paired_summary"] = paired.to_dict(orient="records")
    write_json(results / "status.json", status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


def check(args: argparse.Namespace, config: dict[str, Any], subjects: list[str], fractions: tuple[float, ...], folds: tuple[int, ...]) -> None:
    checked = []
    for subject in subjects:
        mi = load_trials(config, subject, "MI")
        split = json.loads(find_split(args.baseline_root, subject).read_text(encoding="utf-8"))
        validate_split(split, config, mi, subject)
        me = load_trials(config, subject, "ME")
        _, scaler, checkpoint_hash = load_frozen_checkpoint(args.checkpoint_root, subject, me.x)
        if len(scaler.mean_uv) != me.x.shape[1]:
            raise RuntimeError(f"Checkpoint channel count mismatch: {subject}")
        for fraction in fractions:
            key = fraction_key(fraction)
            for item in split["folds"]:
                fold = int(item["fold"])
                if fold in folds:
                    selected = np.asarray(item["calibration"][key]["selected"], dtype=np.int64)
                    test = np.asarray(item["outer_test"], dtype=np.int64)
                    if np.intersect1d(selected, test).size:
                        raise RuntimeError(f"Selected/test overlap: {subject}/{key}/{fold}")
        checked.append({"subject": subject, "checkpoint_sha256": checkpoint_hash})
        print(f"PASS {subject}: data/splits/checkpoint verified; no training", flush=True)
    print(json.dumps({"checked_subjects": len(checked), "subjects": subjects, "fractions": fractions, "folds": folds, "smoke": args.smoke}, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "run", "summarize"))
    parser.add_argument("--config", type=Path, default=PACKAGE / "configs" / "eegnet_v34_server.json")
    parser.add_argument("--data-root", type=Path, required=False, default=None)
    parser.add_argument("--baseline-root", type=Path, required=False, default=PACKAGE / "reference")
    parser.add_argument("--checkpoint-root", type=Path, required=False, default=None)
    parser.add_argument("--output-root", type=Path, required=False, default=PACKAGE / "artifacts" / "odd_even_v34_full")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--fractions", type=float, nargs="+", default=list(FRACTIONS))
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(OUTER_FOLDS)))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.action == "summarize":
        summarize(args.output_root)
        return 0
    if args.data_root is None or args.baseline_root is None or args.checkpoint_root is None:
        raise ValueError("check/run require --data-root, --baseline-root, and --checkpoint-root")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard index/count")
    fractions = tuple(float(value) for value in args.fractions)
    if not fractions or len(set(fractions)) != len(fractions) or not set(fractions) <= set(FRACTIONS):
        raise ValueError(f"Fractions must be distinct members of {FRACTIONS}")
    folds = tuple(int(value) for value in args.folds)
    if not folds or not set(folds) <= set(range(OUTER_FOLDS)):
        raise ValueError("Folds must be a non-empty subset of 0..4")
    config = load_protocol(args.config, args.data_root)
    subjects = parse_subjects(args.subjects, config)
    subjects = [subject for index, subject in enumerate(subjects) if index % args.shard_count == args.shard_index]
    if args.smoke:
        subjects, fractions, folds = subjects[:1], fractions[:1], folds[:1]
    if not subjects:
        raise RuntimeError("No subjects assigned to this shard")
    script_hash = sha256_file(Path(__file__))
    print(json.dumps({
        "action": args.action, "method_family": "odd_reference_plus_v34", "device": args.device,
        "subjects": len(subjects), "fractions": fractions, "folds": folds,
        "shard": f"{args.shard_index}/{args.shard_count}", "output": str(args.output_root),
        "total_experiment_folds": len(subjects) * len(fractions) * len(folds),
        "confirmatory_claims_allowed": False,
    }, ensure_ascii=False), flush=True)
    if args.action == "check":
        check(args, config, subjects, fractions, folds)
        return 0
    if not torch.cuda.is_available() and not args.smoke:
        raise RuntimeError("CUDA is required for a full server run; --smoke may be used for CPU preflight")
    device = torch.device(args.device)
    for index, subject in enumerate(subjects, 1):
        print(f"[{index}/{len(subjects)}] RUN {subject}", flush=True)
        run_subject(subject, config, args.baseline_root, args.checkpoint_root, args.output_root, fractions, folds, device, script_hash)
        summarize(args.output_root)
    summarize(args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
