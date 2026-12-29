"""Automated integrity checks for pipeline outputs (leakage, balance, metrics).

Usage (from the project root):
    python scripts/verify_pipeline.py --mode demo
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from scabiesml import DEFAULT_CONFIG, METRIC_ORDER, ROOT, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "full"], default="demo")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config = load_config(args.config)
    mode = args.mode
    proc_dir = ROOT / "data" / "processed" / mode
    res_dir = ROOT / "results" / mode

    manifest = pd.read_csv(proc_dir / "split_manifest.csv")
    preds = pd.read_csv(res_dir / "test_predictions.csv")
    metrics = json.loads((res_dir / "test_metrics.json").read_text(encoding="utf-8"))

    # 1. Patient anti-leakage
    leaks = int((manifest.groupby("group")["split"].nunique() > 1).sum())
    assert leaks == 0, f"Patient leakage detected: {leaks} patients across multiple splits"

    # 2. 1:1 training balance
    train = manifest[manifest["split"] == "train"]
    train_counts = train["label"].value_counts().to_dict()
    if config["split"]["balance_train"]:
        assert train_counts.get("SCABIES") == train_counts.get("NON-SCABIES"), (
            f"Training split is not 1:1 balanced: {train_counts}"
        )

    # 3. Relative paths inside data/raw/{mode}/
    prefix = f"data/raw/{mode}/"
    assert manifest["src_path"].str.startswith(prefix).all(), (
        f"Found paths outside {prefix}"
    )
    assert all((ROOT / p).is_file() for p in manifest["src_path"]), "Missing raw image path"

    # 4. Prediction & metric consistency
    n_test = int((manifest["split"] == "test").sum())
    assert len(preds) == n_test, f"Prediction rows ({len(preds)}) != test split ({n_test})"
    cm_sum = metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"]
    assert cm_sum == n_test, f"Confusion matrix sum ({cm_sum}) != n_test ({n_test})"
    for k in METRIC_ORDER:
        val = float(metrics[k])
        assert not math.isnan(val) and 0.0 <= val <= 1.0, f"Invalid metric {k}={val}"

    print(
        f"OK [{mode}]: 0% patient leakage ({manifest['group'].nunique()} patients), "
        f"train 1:1 ({train_counts['SCABIES']}+{train_counts['NON-SCABIES']}), "
        f"n_test={n_test}, AUROC={metrics['auroc']:.4f}, accuracy={metrics['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
