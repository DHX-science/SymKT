"""Run the five unfinished OpenBMI cross-session representation heads."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
BACKBONES = ("eegconformer", "eegnex", "eegtcnet", "atcnet", "msvtnet")


def resolve_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--prepared", required=True)
    parser.add_argument(
        "--shared-eegnet-results",
        required=True,
        help="completed 160 Hz EEGNet cross-session result root",
    )
    parser.add_argument(
        "--output",
        required=True,
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 55))
    args = parser.parse_args()

    if not args.gpus or len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus must contain distinct device indices")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if any(gpu < 0 or gpu >= torch.cuda.device_count() for gpu in args.gpus):
        parser.error(f"requested GPUs {args.gpus}, visible devices: {torch.cuda.device_count()}")
    if args.threads < 1:
        parser.error("--threads must be at least 1")

    data_root = resolve_path(args.prepared)
    shared_root = resolve_path(args.shared_eegnet_results)
    output_root = resolve_path(args.output)
    if not (data_root / "audit.json").is_file():
        parser.error(f"prepared OpenBMI audit file not found: {data_root / 'audit.json'}")
    if not shared_root.is_dir():
        parser.error(f"EEGNet result directory not found: {shared_root}")

    subjects = list(args.subjects or range(1, 55))

    def run_shard(shard_index, gpu):
        shard = subjects[shard_index::len(args.gpus)]
        if not shard:
            return
        print(
            f"GPU {gpu}: S{shard[0]:02d}..S{shard[-1]:02d}, "
            f"{len(shard)} subjects, {', '.join(args.backbones)}",
            flush=True,
        )
        command = [
            sys.executable,
            "-u",
            str(ROOT / "benchmark.py"),
            "--setting",
            "cross_session",
            "--data",
            str(data_root),
            "--output",
            str(output_root),
            "--shared-eegnet-results",
            str(shared_root),
            "--device",
            f"cuda:{gpu}",
            "--threads",
            str(args.threads),
            "--backbones",
            *args.backbones,
            "--subjects",
            *map(str, shard),
        ]
        subprocess.run(command, cwd=ROOT, check=True)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(run_shard, index, gpu) for index, gpu in enumerate(args.gpus)]
        for future in futures:
            future.result()

    if set(subjects) == set(range(1, 55)):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "report.py"),
                "--output",
                str(output_root),
                "--setting",
                "cross_session",
                "--backbones",
                *args.backbones,
            ],
            cwd=ROOT,
            check=True,
        )
    else:
        print("Partial subject run complete; full-cohort reporting was skipped.", flush=True)


if __name__ == "__main__":
    main()
