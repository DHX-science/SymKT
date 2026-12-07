"""Run a frozen-feature SymKT episode or an installation smoke check."""

import argparse
import json
from pathlib import Path

import numpy as np

from .decoder import decode

INPUTS = ("source_h", "source_ht", "source_y", "support_h", "support_ht", "support_y",
          "query_h", "query_ht", "permutation")


def synthetic_episode(classes=4):
    rng = np.random.default_rng(5101)
    permutation = np.arange(classes)
    permutation[:2] = [1, 0]
    template = rng.normal(size=(classes, 3, 5))
    arrays = {}
    for split, count in (("source", 8), ("support", 4), ("query", 3)):
        labels = np.repeat(np.arange(classes), count)
        arrays[split + "_h"] = template[labels] + rng.normal(scale=.3, size=(len(labels), 3, 5))
        arrays[split + "_ht"] = template[permutation[labels]] + rng.normal(
            scale=.3, size=(len(labels), 3, 5))
        if split != "query":
            arrays[split + "_y"] = labels
    return dict(arrays, permutation=permutation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="run deterministic synthetic binary and four-class episodes")
    smoke.add_argument("--write-example", type=Path)
    predict = sub.add_parser("predict", help="run an episode from a NumPy NPZ file")
    predict.add_argument("features", type=Path)
    predict.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "smoke":
        for classes in (2, 4):
            result = decode(**synthetic_episode(classes))
            if not np.isfinite(result["scores"]).all() or result["scores"].shape != (3 * classes, classes):
                raise RuntimeError("Unexpected synthetic output")
            print(f"Synthetic {classes}-class smoke check passed")
        if args.write_example:
            np.savez_compressed(args.write_example, **synthetic_episode())
        return
    with np.load(args.features, allow_pickle=False) as data:
        missing = set(INPUTS) - set(data)
        if missing:
            parser.error("missing NPZ arrays " + ", ".join(sorted(missing)))
        result = decode(**{key: data[key] for key in INPUTS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, scores=result["scores"], prediction=result["prediction"],
                        shared_scores=result["shared_scores"], gate_json=json.dumps(result["gate"]))


if __name__ == "__main__":
    main()
