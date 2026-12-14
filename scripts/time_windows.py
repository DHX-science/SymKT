"""Run a BCI IV 2a cross-session temporal transfer analysis from archived inputs."""

import argparse
import csv
import json
import sys
from pathlib import Path
from contextlib import contextmanager
from zipfile import ZipFile

import numpy as np
import torch
from threadpoolctl import threadpool_limits


RATE = 160
WINDOW = RATE
STARTS = np.arange(0, 3 * RATE + 1, RATE // 2)
CENTERS = (STARTS + WINDOW / 2) / RATE
BUDGET = 18
LABEL_MAP = [1, 0, 2, 3]


@contextmanager
def benchmark_files(path):
    """Read an unpacked EEGNet output directory or its archived ZIP."""
    if path.is_dir():
        yield lambda member: (path / member).open("rb")
        return
    with ZipFile(path) as archive:
        suffix = "S01/fold.json"
        roots = [name[:-len(suffix)] for name in archive.namelist()
                 if name.endswith("bci2a/eegnet/" + suffix) or name == suffix]
        if len(roots) != 1:
            raise ValueError("Expected one BCI IV 2a EEGNet run in the ZIP")
        yield lambda member: archive.open(roots[0] + member)


def load_data(person, session, cache, read_bci):
    stem = f"A{person:02d}{session}"
    record = json.loads((cache / f"{stem}.json").read_text(encoding="utf-8"))
    return read_bci(cache, person, 1 if session == "T" else 2, record)[0]


def indices(all_ids, selected):
    positions = {name: i for i, name in enumerate(all_ids)}
    return np.array([positions[name] for name in selected])


def extract_windows(model, standardized, device):
    """Embed each observed window at the same input positions in source-z units."""
    offset = (standardized.shape[-1] - WINDOW) // 2
    features = []
    with torch.inference_mode():
        for start in STARTS:
            blocks = []
            for batch in np.split(standardized, np.arange(32, len(standardized), 32)):
                padded = np.zeros_like(batch)
                padded[..., offset:offset + WINDOW] = batch[..., start:start + WINDOW]
                values = model.forward_features(torch.from_numpy(padded).to(device))
                blocks.append(values.squeeze(2).cpu().numpy().astype(np.float64))
            features.append(np.concatenate(blocks))
    return np.stack(features)


def extract_full(model, standardized, device):
    with torch.inference_mode():
        return np.concatenate([
            model.forward_features(torch.from_numpy(batch).to(device))
            .squeeze(2).cpu().numpy().astype(np.float64)
            for batch in np.split(standardized, np.arange(16, len(standardized), 16))
        ])


def window_kernels(train, query, n_source, bandwidths, feature_kernel):
    """Compute train/train and query/train blocks using scales from source trials."""
    n_train = train[0].shape[0]
    n_total = n_train + query[0].shape[0]
    bank = {}
    for name, train_values, query_values in zip(("odd", "even"), train, query):
        odd = name == "odd"
        scales = bandwidths(train_values[:n_source])
        fit_block = feature_kernel(train_values, train_values, scales, odd)
        test_block = feature_kernel(query_values, train_values, scales, odd)
        scale = max(float(np.diag(fit_block)[:n_source].mean()), 1e-8)
        kernel = np.zeros((n_total, n_total))
        kernel[:n_train, :n_train] = fit_block / scale
        kernel[n_train:, :n_train] = test_block / scale
        kernel[:n_train, n_train:] = test_block.T / scale
        bank[name] = kernel
    return bank


def source_only(bank, labels, query, shared_fit, label_geometry):
    b, em, ep = label_geometry(LABEL_MAP)
    fit = shared_fit(
        bank["odd"], bank["even"], np.arange(len(labels)),
        np.sqrt(2) * b[labels], len(labels), em, ep,
    )
    return np.sqrt(2) * (fit.predict(query, bias=False) + fit.residual.mean(0)) @ b.T


def accuracy(scores, test_labels):
    return 100 * (scores.argmax(axis=-1) == test_labels).mean(axis=-1)


def run(person, open_member, args, read_bci, build_model, standardizer, kernels):
    member = f"S{person:02d}"
    with open_member(f"{member}/fold.json") as file:
        fold = json.load(file)
    with open_member(f"{member}/budget_{BUDGET}.json") as file:
        recorded = json.load(file)
    with open_member(f"{member}/source.pt") as file:
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    source = load_data(person, "T", args.prepared, read_bci)
    target = load_data(person, "E", args.prepared, read_bci)
    support = indices(target["ids"], fold["supports"][str(BUDGET)])
    test = indices(target["ids"], fold["query"])
    assert fold["source_sessions"] == [[person, 1]] and fold["target_session"] == [person, 2]
    assert fold["identity"] == recorded["identity"]
    assert recorded["support_ids"] == target["ids"][support].tolist()
    assert recorded["query_ids"] == target["ids"][test].tolist()
    assert not np.intersect1d(support, test).size
    assert np.array_equal(np.bincount(target["y"][support]), np.repeat(BUDGET, 4))
    assert np.array_equal(np.bincount(target["y"][test]), np.repeat(20, 4))
    sy, uy, ty = source["y"], target["y"][support], target["y"][test]
    assert np.array_equal(ty, recorded["y_true"])
    assert np.array_equal(source["mirror"], target["mirror"])
    mirror = target["mirror"]
    sx, tx = [row["x"] * np.float32(1e-6) for row in (source, target)]
    state = checkpoint["weights"]
    scaler = standardizer.from_dict(checkpoint["scaler"])
    ns = len(sy)
    n_train = ns + len(uy)
    calibrated_ids = np.arange(ns, n_train)
    trials = np.concatenate((sx, tx[support], tx[test]))
    standardized = scaler.transform(trials)
    standardized_mirror = scaler.transform(trials[:, mirror])
    model = build_model(sx.shape[1], sx.shape[2], RATE, 4).to(args.device).eval()
    model.load_state_dict(state)

    # The unmasked benchmark verifies signal preparation, weights and trial ordering.
    h = extract_full(model, standardized, args.device)
    ht = extract_full(model, standardized_mirror, args.device)
    full_branches = ((h - ht) / 2, (h + ht) / 2)
    full_bank = window_kernels([branch[:n_train] for branch in full_branches],
                               [branch[n_train:] for branch in full_branches],
                               ns, kernels.bandwidths, kernels.feature_kernel)
    full, _ = kernels.structured_predict(full_bank, ns, sy, calibrated_ids, uy,
                                          np.arange(n_train, len(trials)), LABEL_MAP)
    archived = np.asarray(recorded["scores"]["task"])
    replay = full["reakt_complete"]
    agreements = int(np.sum(replay.argmax(1) == archived.argmax(1)))
    score_error = float(np.max(np.abs(replay - archived)))
    print(f"S{person:02d}: full-epoch replay {agreements}/{len(ty)}, "
          f"maximum score difference {score_error:.3g}", flush=True)
    if agreements != len(ty) or score_error > 1e-3:
        raise ValueError("Full-epoch replay did not verify the input provenance")

    original = extract_windows(model, standardized, args.device)
    flipped = extract_windows(model, standardized_mirror, args.device)
    difference, mean = (original - flipped) / 2, (original + flipped) / 2
    queries = [branch[:, n_train:].reshape(-1, *branch.shape[2:])
               for branch in (difference, mean)]
    query_ids = np.arange(n_train, n_train + len(STARTS) * len(ty))
    rows = []
    for window, train_time in enumerate(CENTERS):
        train = [difference[window, :n_train], mean[window, :n_train]]
        bank = window_kernels(train, queries, ns, kernels.bandwidths, kernels.feature_kernel)
        shifted, _ = kernels.structured_predict(bank, ns, sy, calibrated_ids, uy,
                                                 query_ids, LABEL_MAP)
        zero = source_only(bank, sy, query_ids, kernels.SharedFit, kernels.label_geometry)
        pred_zero = zero.reshape(len(STARTS), len(ty), -1)
        pred_calibrated = shifted["reakt_complete"].reshape(len(STARTS), len(ty), -1)
        for test_time, baseline, calibrated in zip(
            CENTERS, accuracy(pred_zero, ty), accuracy(pred_calibrated, ty)
        ):
            rows.append((person, train_time, test_time, baseline, calibrated,
                         calibrated - baseline))
    print(f"S{person:02d}: completed {len(rows)} window pairs", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "mi_transfer"))
    from symkt import _kernels as bci_kernels
    from bci_data import read_bci
    from eegmmidb_within.deep import ChannelStandardizer
    from eegmmidb_within.domain_baselines import build_exact_eegnet_with_features

    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    rows = []
    with benchmark_files(args.archive) as open_member, threadpool_limits(limits=2):
        for person in range(1, 10):
            rows.extend(run(person, open_member, args, read_bci,
                            build_exact_eegnet_with_features, ChannelStandardizer, bci_kernels))
    assert len(rows) == 441
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("subject", "fit_time", "test_time", "source_only_pct",
                         "calibrated_pct", "gain_pp"))
        writer.writerows(rows)
    tmp.replace(args.output)
    print(f"Wrote {len(rows)} results to {args.output}")


if __name__ == "__main__":
    main()
