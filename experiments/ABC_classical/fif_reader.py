from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TrialSet:
    subject: str
    modality: str
    x: np.ndarray
    y: np.ndarray
    runs: np.ndarray
    trial_ids: np.ndarray
    ch_names: tuple[str, ...]
    sfreq: float

    def take(self, indices: np.ndarray | list[int]) -> "TrialSet":
        index = np.asarray(indices, dtype=np.int64)
        return TrialSet(
            subject=self.subject,
            modality=self.modality,
            x=self.x[index],
            y=self.y[index],
            runs=self.runs[index],
            trial_ids=self.trial_ids[index],
            ch_names=self.ch_names,
            sfreq=self.sfreq,
        )


def trialset_manifest(trials: TrialSet) -> dict[str, Any]:
    """Return a complete, order-sensitive identity for a loaded trial set."""
    metadata = {
        "subject": trials.subject,
        "modality": trials.modality,
        "shape": list(trials.x.shape),
        "x_dtype": str(trials.x.dtype),
        "sfreq": float(trials.sfreq),
        "ch_names": list(trials.ch_names),
        "trial_ids": trials.trial_ids.tolist(),
        "labels": np.asarray(trials.y, dtype=np.int64).tolist(),
        "runs": trials.runs.tolist(),
    }
    digest = hashlib.sha256()
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)
    signal = np.ascontiguousarray(trials.x, dtype="<f4")
    signal_bytes = signal.tobytes()
    digest.update(len(signal_bytes).to_bytes(8, "big"))
    digest.update(signal_bytes)
    return {**metadata, "content_sha256": digest.hexdigest()}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_files_manifest(config: dict[str, Any], subject: str, modality: str) -> list[dict[str, Any]]:
    modality = modality.upper()
    files: list[dict[str, Any]] = []
    root = Path(config["data_root"]) / modality
    for run in config["runs"][modality]:
        path = root / f"{subject}_{run}_epo.fif"
        if not path.is_file():
            raise FileNotFoundError(f"Missing required recording for source manifest: {path}")
        files.append(
            {
                "run": run,
                "file_name": path.name,
                "size_bytes": int(path.stat().st_size),
                "sha256": _file_sha256(path),
            }
        )
    return files


def frozen_dataset_manifest(config: dict[str, Any], trials: TrialSet) -> dict[str, Any]:
    """Bind a split to exact FIF bytes and the ordered trial interpretation."""
    manifest: dict[str, Any] = {
        "subject": trials.subject,
        "modality": trials.modality,
        "n_trials": int(len(trials.y)),
        "trial_ids": trials.trial_ids.tolist(),
        "labels": np.asarray(trials.y, dtype=np.int64).tolist(),
        "runs": trials.runs.tolist(),
        "sampling_rate": float(config.get("sampling_rate", trials.sfreq)),
        "input_interval_seconds": config.get("input_interval_seconds"),
        "input_samples": config.get("input_samples"),
    }
    if config.get("data_root") and config.get("runs"):
        manifest["source_files"] = source_files_manifest(config, trials.subject, trials.modality)
    else:
        manifest["loaded_trialset"] = trialset_manifest(trials)
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**manifest, "manifest_sha256": hashlib.sha256(encoded).hexdigest()}


def _read_epochs(path: Path):
    # MNE 1.8 can spend several minutes importing numba/llvmlite in the
    # existing CUDA environment.  numba is optional for FIF loading; masking
    # only that optional module keeps the reader on the same MNE code path and
    # does not alter the signal data or protocol.
    if os.environ.get("EEGMMIDB_DISABLE_NUMBA", "1") == "1":
        sys.modules.setdefault("numba", None)
    try:
        import mne
    except ImportError as error:
        raise RuntimeError("MNE is required to read FIF files; install the project dependencies") from error
    return mne.read_epochs(path, preload=True, verbose="ERROR")


def load_trials(config: dict[str, Any], subject: str, modality: str = "MI") -> TrialSet:
    modality = modality.upper()
    if modality not in config["runs"]:
        raise ValueError(f"Unknown modality {modality!r}")

    root = Path(config["data_root"]) / modality
    expected_sfreq = float(config["sampling_rate"])
    start_s, stop_s = (float(value) for value in config["input_interval_seconds"])
    expected_samples = int(config["input_samples"])
    event_labels = {str(key): int(value) for key, value in config["event_labels"].items()}

    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_runs: list[str] = []
    all_ids: list[str] = []
    expected_channels: tuple[str, ...] | None = None

    for run in config["runs"][modality]:
        path = root / f"{subject}_{run}_epo.fif"
        if not path.is_file():
            raise FileNotFoundError(f"Missing required recording: {path}")
        epochs = _read_epochs(path)
        sfreq = float(epochs.info["sfreq"])
        if not np.isclose(sfreq, expected_sfreq):
            raise ValueError(f"{path}: expected {expected_sfreq} Hz, found {sfreq} Hz")

        channels = tuple(epochs.ch_names)
        if expected_channels is None:
            expected_channels = channels
        elif channels != expected_channels:
            raise ValueError(f"{path}: channel names/order differ from previous runs")

        missing_events = sorted(set(event_labels) - set(epochs.event_id))
        if missing_events:
            raise ValueError(f"{path}: missing event labels {missing_events}")

        start = int(epochs.time_as_index(start_s, use_rounding=True)[0])
        stop = int(epochs.time_as_index(stop_s, use_rounding=True)[0])
        if stop - start != expected_samples:
            raise ValueError(
                f"{path}: interval [{start_s}, {stop_s}) gives {stop - start} samples, "
                f"expected {expected_samples}"
            )
        data = epochs.get_data(copy=True)[:, :, start:stop]
        if data.shape[2] != expected_samples:
            raise ValueError(f"{path}: unexpected cropped shape {data.shape}")
        if not np.isfinite(data).all():
            raise ValueError(f"{path}: non-finite signal values")

        code_to_label = {int(epochs.event_id[name]): label for name, label in event_labels.items()}
        for trial_index, event_code in enumerate(epochs.events[:, 2]):
            code = int(event_code)
            if code not in code_to_label:
                raise ValueError(f"{path}: unexpected event code {code}")
            label = code_to_label[code]
            all_x.append(data[trial_index].astype(np.float32, copy=False))
            all_y.append(label)
            all_runs.append(run)
            all_ids.append(f"{subject}_{modality}_{run}_{trial_index:02d}")

    if expected_channels is None or not all_x:
        raise ValueError(f"{subject} {modality}: no trials")

    return TrialSet(
        subject=subject,
        modality=modality,
        x=np.stack(all_x).astype(np.float32, copy=False),
        y=np.asarray(all_y, dtype=np.int64),
        runs=np.asarray(all_runs),
        trial_ids=np.asarray(all_ids),
        ch_names=expected_channels,
        sfreq=expected_sfreq,
    )


def available_subjects(config: dict[str, Any], modality: str = "MI") -> list[str]:
    modality = modality.upper()
    root = Path(config["data_root"]) / modality
    subjects = {path.name.split("_", 1)[0] for path in root.glob("S???_R??_epo.fif")}
    return sorted(subjects)


def audit_subject(config: dict[str, Any], subject: str, full: bool = True) -> dict[str, Any]:
    row: dict[str, Any] = {"subject": subject, "ok": True, "issues": []}
    for modality, runs in config["runs"].items():
        paths = [Path(config["data_root"]) / modality / f"{subject}_{run}_epo.fif" for run in runs]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            row["ok"] = False
            row["issues"].append({"modality": modality, "missing": missing})
            continue
        if full:
            try:
                trials = load_trials(config, subject, modality)
            except Exception as error:
                row["ok"] = False
                row["issues"].append({"modality": modality, "error": f"{type(error).__name__}: {error}"})
            else:
                row[modality] = {
                    "n_trials": int(len(trials.y)),
                    "class_counts": {str(label): int(np.sum(trials.y == label)) for label in np.unique(trials.y)},
                    "run_counts": {run: int(np.sum(trials.runs == run)) for run in np.unique(trials.runs)},
                    "shape": list(trials.x.shape),
                    "sfreq": trials.sfreq,
                }
    return row
