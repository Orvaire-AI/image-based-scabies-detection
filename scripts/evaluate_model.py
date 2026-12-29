"""Evaluate the saved Inception-v3 checkpoint on the held-out test set.

Computes clinical classification metrics (Accuracy, Balanced Accuracy, AUROC,
AUPRC, Sensitivity, Specificity, Precision, F1-Scabies, Confusion Matrix),
per-source accuracy breakdown, and ROC / Precision-Recall curve coordinates.

Usage (from the project root):
    python scripts/evaluate_model.py --mode demo [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_curve, roc_curve

from scabiesml import (
    DEFAULT_CONFIG,
    ROOT,
    compute_clinical_metrics,
    configure_seeds,
    get_mode_config,
    load_config,
    make_tf_dataset,
    source_display_map,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "full"], default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    mode, mcfg = get_mode_config(config, args.mode)
    seed = int(config["seed"])
    configure_seeds(seed, deterministic_ops=bool(config.get("deterministic_ops", False)))

    import keras

    manifest_path = args.manifest or (ROOT / "data" / "processed" / mode / "split_manifest.csv")
    model_path = args.model or (ROOT / "results" / mode / "model" / "best_model.keras")
    out_dir = args.out_dir or (ROOT / "results" / mode)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_manifest = pd.read_csv(manifest_path)
    df_test = df_manifest[df_manifest["split"] == "test"].reset_index(drop=True)
    df_test["abs_path"] = df_test["src_path"].map(lambda p: str((ROOT / p).resolve()))
    df_test["y"] = (df_test["label"] == config["positive_label"]).astype(int)

    test_ds = make_tf_dataset(
        df_test["abs_path"].to_numpy(),
        df_test["y"].to_numpy(),
        img_size=int(mcfg["img_size"]),
        batch_size=int(mcfg["batch_size"]),
        seed=seed,
        training=False,
    )

    model = keras.models.load_model(str(model_path))
    test_prob = model.predict(test_ds, verbose=0).ravel()
    threshold = float(config["evaluation"]["decision_threshold"])

    df_pred = df_test[["filename", "source", "dataset", "group", "location"]].copy()
    df_pred["true_label"] = df_test["y"].to_numpy()
    df_pred["probability_class_1"] = test_prob
    df_pred["predicted_label"] = (test_prob >= threshold).astype(int)
    df_pred["correct"] = df_pred["true_label"] == df_pred["predicted_label"]
    df_pred["outcome"] = np.select(
        [
            df_pred["correct"] & (df_pred["true_label"] == 1),
            df_pred["correct"] & (df_pred["true_label"] == 0),
            ~df_pred["correct"] & (df_pred["true_label"] == 0),
        ],
        ["TP", "TN", "FP"],
        default="FN",
    )
    df_pred.to_csv(out_dir / "test_predictions.csv", index=False)

    y_true = df_pred["true_label"].to_numpy()
    metrics = compute_clinical_metrics(y_true, test_prob, threshold=threshold)
    (out_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8"
    )

    # Per-source accuracy breakdown
    display_map = source_display_map(config)
    src_rows = []
    for source_code, grp in df_pred.groupby("source", sort=True):
        src_rows.append(
            {
                "source": source_code,
                "disease_category": display_map.get(source_code, source_code),
                "dataset": grp["dataset"].iloc[0],
                "true_class": "SCABIES" if grp["true_label"].iloc[0] == 1 else "NON-SCABIES",
                "n_images": int(len(grp)),
                "n_patients": int(grp["group"].nunique()),
                "n_correct": int(grp["correct"].sum()),
                "accuracy": round(float(grp["correct"].mean()), 4),
                "mean_prob_scabies": round(float(grp["probability_class_1"].mean()), 4),
            }
        )
    pd.DataFrame(src_rows).to_csv(out_dir / "source_metrics.tsv", sep="\t", index=False)

    # ROC and PR curve coordinates
    fpr, tpr, roc_thr = roc_curve(y_true, test_prob)
    pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_thr}).to_csv(
        out_dir / "roc_curve.tsv", sep="\t", index=False
    )

    prec, rec, pr_thr = precision_recall_curve(y_true, test_prob)
    pr_thr_padded = np.append(pr_thr, np.nan)
    pd.DataFrame({"recall": rec, "precision": prec, "threshold": pr_thr_padded}).to_csv(
        out_dir / "pr_curve.tsv", sep="\t", index=False
    )

    m = metrics
    print(f"=== TEST SET CLINICAL EVALUATION [{mode}] (n = {m['n_test']}) ===")
    print(f"Accuracy          : {m['accuracy']:.4f} ({m['accuracy'] * 100:.2f}%)")
    print(f"Balanced Accuracy : {m['balanced_accuracy']:.4f}")
    print(f"AUROC             : {m['auroc']:.4f}")
    print(f"AUPRC             : {m['auprc']:.4f}")
    print(f"Sensitivity (TPR) : {m['sensitivity']:.4f} ({m['tp']}/{m['tp'] + m['fn']})")
    print(f"Specificity (TNR) : {m['specificity']:.4f} ({m['tn']}/{m['tn'] + m['fp']})")
    print(f"Precision (PPV)   : {m['precision']:.4f}")
    print(f"F1-Score (SCABIES): {m['f1_scabies']:.4f}")
    print(f"Confusion Matrix  : TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}\n")
    print(
        classification_report(
            y_true,
            df_pred["predicted_label"],
            target_names=config["classes"],
            digits=4,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
