"""Build patient-grouped train/val/test splits and 1:1 balanced training manifest.

Faithfully implements the methodology of `Data_Preparation_Balancing_FIXED_(1).ipynb`:
1. Index all images across SCAB_original (2 classes) and SkinDisNet Preprocessed
   (6 classes), mapped to binary labels SCABIES vs NON-SCABIES.
2. Assign globally unique patient keys (`SCAB_PAT_###`, `SKIN_P_###`) and
   SkinDisNet lesion locations, checking for missing IDs or conflicting labels.
3. Perform two-stage patient-grouped `StratifiedGroupKFold` (7 folds -> test,
   then 6 folds on trainval -> val/train) with strict 0% patient-leakage checks.
4. Balance ONLY the training split 1:1 by preserving all SCABIES and all
   `SCABorig_Healthy` images, and undersampling SkinDisNet NON-SCABIES while
   prioritizing diversity across `patient|location` units.
5. Export `split_manifest.csv` (using project-relative paths without duplicating
   raw image files) plus summary TSV tables for the Quarto report.

Usage (from the project root):
    python scripts/prepare_dataset.py --mode demo [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scabiesml import DEFAULT_CONFIG, ROOT, load_config, source_display_map


def build_index(raw_dir: Path, config: dict) -> tuple[pd.DataFrame, dict[str, int]]:
    skin_meta_path = raw_dir / config["metadata_files"]["skindisnet"]
    if not skin_meta_path.is_file():
        raise FileNotFoundError(f"Missing SkinDisNet metadata: {skin_meta_path}")

    meta_skin = pd.read_csv(skin_meta_path)
    required_skin_cols = {"Image_id", "Patient_id"}
    missing_cols = required_skin_cols - set(meta_skin.columns)
    if missing_cols:
        raise ValueError(f"Missing required SkinDisNet metadata columns: {missing_cols}")

    if "Leision_location" in meta_skin.columns:
        loc_col = "Leision_location"
    elif "Lesion_location" in meta_skin.columns:
        loc_col = "Lesion_location"
    else:
        loc_col = None

    skin_meta = meta_skin.copy()
    skin_meta["_image_key"] = skin_meta["Image_id"].astype(str).str.strip()
    skin_meta["_patient_key"] = skin_meta["Patient_id"].astype("string").str.strip()
    skin_patient_map = dict(zip(skin_meta["_image_key"], skin_meta["_patient_key"]))

    if loc_col is not None:
        skin_meta["_location_key"] = (
            skin_meta[loc_col].astype("string").str.strip().str.lower().fillna("unknown")
        )
        skin_location_map = dict(zip(skin_meta["_image_key"], skin_meta["_location_key"]))
    else:
        skin_location_map = {}

    scab_meta_path = raw_dir / config["metadata_files"]["scab"]
    meta_info = {
        "skindisnet_meta_rows": len(meta_skin),
        "scab_meta_rows": len(pd.read_csv(scab_meta_path)) if scab_meta_path.is_file() else 0,
    }

    img_ext = {ext.lower() for ext in config["image_extensions"]}
    records: list[dict[str, str | None]] = []

    for src in config["sources"]:
        src_dir = raw_dir / src["rel_dir"]
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing source folder: {src_dir}")

        source_code = src["source_code"]
        label = src["label"]
        dataset = src["dataset"]

        for filename in sorted(os.listdir(src_dir)):
            if Path(filename).suffix.lower() not in img_ext:
                continue

            full_path = src_dir / filename
            rel_path = full_path.resolve().relative_to(ROOT).as_posix()
            image_id = Path(filename).stem.strip()

            if source_code.startswith("SCABorig"):
                match = re.search(r"PAT_\d+", filename)
                patient_id = match.group() if match else None
                group = f"SCAB_{patient_id}" if patient_id else None
                location = "unknown"
            else:
                patient_id = skin_patient_map.get(image_id)
                if patient_id is None or pd.isna(patient_id) or str(patient_id).strip() in {
                    "",
                    "<NA>",
                    "nan",
                }:
                    group = None
                else:
                    group = f"SKIN_{str(patient_id).strip()}"
                location = str(skin_location_map.get(image_id, "unknown") or "unknown")

            records.append(
                {
                    "src_path": rel_path,
                    "original_filename": filename,
                    "filename": f"{source_code}_{filename}",
                    "image_id": image_id,
                    "label": label,
                    "source": source_code,
                    "dataset": dataset,
                    "group": group,
                    "location": location,
                }
            )

    df_all = pd.DataFrame(records)
    if df_all.empty:
        raise ValueError(f"No images found under {raw_dir}")

    # Data quality assertions (matching notebook section 5.2)
    patients_multi_label = int((df_all.groupby("group")["label"].nunique() > 1).sum())
    assert int(df_all["group"].isna().sum()) == 0, "Missing patient IDs detected."
    assert int(df_all["src_path"].duplicated().sum()) == 0, "Duplicate source paths detected."
    assert int(df_all["filename"].duplicated().sum()) == 0, "Duplicate output filenames detected."
    assert all((ROOT / p).is_file() for p in df_all["src_path"]), "Missing image files detected."
    assert patients_multi_label == 0, "A patient appears in multiple binary classes."

    return df_all, meta_info


def split_and_balance(
    df_all: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = int(config["seed"])
    pos_label = str(config["positive_label"])
    split_cfg = config["split"]
    test_n = int(split_cfg["test_n_splits"])
    val_n = int(split_cfg["val_n_splits"])

    y = (df_all["label"] == pos_label).astype(int).to_numpy()
    groups = df_all["group"].to_numpy()

    sgkf_test = StratifiedGroupKFold(n_splits=test_n, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf_test.split(df_all, y, groups))

    sgkf_val = StratifiedGroupKFold(n_splits=val_n, shuffle=True, random_state=seed)
    train_rel, val_rel = next(
        sgkf_val.split(df_all.iloc[trainval_idx], y[trainval_idx], groups[trainval_idx])
    )

    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    df_split = df_all.copy()
    df_split["split"] = ""
    df_split.loc[train_idx, "split"] = "train"
    df_split.loc[val_idx, "split"] = "val"
    df_split.loc[test_idx, "split"] = "test"

    assert df_split["split"].isin(["train", "val", "test"]).all(), "Invalid split assignment."
    leaked = int((df_split.groupby("group")["split"].nunique() > 1).sum())
    assert leaked == 0, f"Patient leakage detected before balancing for {leaked} patients."

    # Fold diagnostics table (stages 1 & 2)
    diag_rows = []
    for fold, (_, f_idx) in enumerate(sgkf_test.split(df_all, y, groups), start=1):
        sub = df_all.iloc[f_idx]
        diag_rows.append(
            {
                "stage": "stage1_test",
                "fold": fold,
                "selected_role": "test" if fold == 1 else "",
                "patients": int(sub["group"].nunique()),
                "images": int(len(sub)),
                "scabies": int((sub["label"] == "SCABIES").sum()),
                "non_scabies": int((sub["label"] == "NON-SCABIES").sum()),
            }
        )
    trainval_df = df_all.iloc[trainval_idx]
    for fold, (_, f_idx) in enumerate(
        sgkf_val.split(trainval_df, y[trainval_idx], groups[trainval_idx]), start=1
    ):
        sub = trainval_df.iloc[f_idx]
        diag_rows.append(
            {
                "stage": "stage2_val",
                "fold": fold,
                "selected_role": "val" if fold == 1 else "",
                "patients": int(sub["group"].nunique()),
                "images": int(len(sub)),
                "scabies": int((sub["label"] == "SCABIES").sum()),
                "non_scabies": int((sub["label"] == "NON-SCABIES").sum()),
            }
        )
    fold_diagnostics = pd.DataFrame(diag_rows)

    # Train-only 1:1 balancing
    df_train = df_split[df_split["split"] == "train"].copy()
    df_val = df_split[df_split["split"] == "val"].copy()
    df_test = df_split[df_split["split"] == "test"].copy()

    scab_train = df_train[df_train["label"] == "SCABIES"].copy()
    non_train = df_train[df_train["label"] == "NON-SCABIES"].copy()

    if split_cfg["preserve_healthy_in_train"]:
        healthy_train = non_train[non_train["source"] == "SCABorig_Healthy"].copy()
        skin_non_train = non_train[non_train["source"] != "SCABorig_Healthy"].copy()
    else:
        healthy_train = non_train.iloc[0:0].copy()
        skin_non_train = non_train.copy()

    skin_non_train["location"] = (
        skin_non_train["location"].fillna("unknown").replace("", "unknown")
    )
    skin_non_train["unit"] = skin_non_train["group"] + "|" + skin_non_train["location"]

    if split_cfg["balance_train"]:
        target_non_count = len(scab_train)
        if len(healthy_train) > target_non_count:
            raise ValueError(
                f"Healthy train count ({len(healthy_train)}) exceeds SCABIES count ({target_non_count})."
            )
        skin_budget = target_non_count - len(healthy_train)
        if skin_budget > len(skin_non_train):
            raise ValueError(
                f"Not enough SkinDisNet NON-SCABIES images ({len(skin_non_train)}) for budget {skin_budget}."
            )
        skin_ranked = skin_non_train.sample(frac=1, random_state=seed).copy()
        skin_ranked["rank"] = skin_ranked.groupby("unit").cumcount() + 1
        skin_kept = skin_ranked.sort_values(["rank"], kind="stable").head(skin_budget).copy()
    else:
        skin_kept = skin_non_train.copy()
        skin_kept["rank"] = 1

    non_kept = pd.concat([healthy_train, skin_kept[df_train.columns]], ignore_index=True)
    train_bal = pd.concat([scab_train, non_kept], ignore_index=True)
    train_bal = train_bal.sample(frac=1, random_state=seed).reset_index(drop=True)

    df_final = pd.concat([train_bal, df_val, df_test], ignore_index=True)
    df_final = df_final.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Final validation assertions (matching notebook section 6.10)
    if split_cfg["balance_train"]:
        tc = train_bal["label"].value_counts().reindex(["SCABIES", "NON-SCABIES"], fill_value=0)
        assert tc["SCABIES"] == tc["NON-SCABIES"], "Training set is not balanced 1:1."
    assert set(df_final[df_final["split"] == "val"]["src_path"]) == set(df_val["src_path"])
    assert set(df_final[df_final["split"] == "test"]["src_path"]) == set(df_test["src_path"])
    assert (df_final.groupby("group")["split"].nunique() <= 1).all(), "Patient leakage detected!"
    assert not df_final["filename"].duplicated().any(), "Duplicate filenames detected!"

    # Summary tables for Quarto reporting
    split_before_after = []
    for stage_name, frame in [("before_balancing", df_split), ("after_balancing", df_final)]:
        for split_name in ("train", "val", "test"):
            sub = frame[frame["split"] == split_name]
            split_before_after.append(
                {
                    "stage": stage_name,
                    "split": split_name,
                    "scabies": int((sub["label"] == "SCABIES").sum()),
                    "non_scabies": int((sub["label"] == "NON-SCABIES").sum()),
                    "total_images": int(len(sub)),
                    "unique_patients": int(sub["group"].nunique()),
                }
            )
    split_summary = pd.DataFrame(split_before_after)

    display_map = source_display_map(config)
    before_src = skin_non_train["source"].value_counts()
    after_src = skin_kept["source"].value_counts()
    disease_bal = (
        pd.DataFrame({"before_undersampling": before_src, "after_undersampling": after_src})
        .fillna(0)
        .astype(int)
    )
    disease_bal.insert(0, "source", disease_bal.index)
    disease_bal.insert(
        1, "disease_category", [display_map.get(s, s) for s in disease_bal["source"]]
    )
    disease_bal = disease_bal.sort_values("before_undersampling", ascending=False).reset_index(
        drop=True
    )

    retention = pd.DataFrame(
        {
            "metric": ["Images", "Unique Patients", "Patient-Location Units"],
            "before_undersampling": [
                int(len(skin_non_train)),
                int(skin_non_train["group"].nunique()),
                int(skin_non_train["unit"].nunique()),
            ],
            "after_undersampling": [
                int(len(skin_kept)),
                int(skin_kept["group"].nunique()),
                int(skin_kept["unit"].nunique()),
            ],
        }
    )
    retention["retention_pct"] = (
        retention["after_undersampling"] / retention["before_undersampling"] * 100.0
    ).round(2)

    overview_rows = []
    for ds_name in ("SCAB_original", "SkinDisNet"):
        sub = df_all[df_all["dataset"] == ds_name]
        overview_rows.append(
            {
                "dataset": ds_name,
                "total_images": int(len(sub)),
                "total_patients": int(sub["group"].nunique()),
                "original_classes": int(sub["source"].nunique()),
                "binary_classes": int(sub["label"].nunique()),
                "scabies_images": int((sub["label"] == "SCABIES").sum()),
                "non_scabies_images": int((sub["label"] == "NON-SCABIES").sum()),
            }
        )
    overview_rows.append(
        {
            "dataset": "Combined",
            "total_images": int(len(df_all)),
            "total_patients": int(df_all["group"].nunique()),
            "original_classes": int(df_all["source"].nunique()),
            "binary_classes": int(df_all["label"].nunique()),
            "scabies_images": int((df_all["label"] == "SCABIES").sum()),
            "non_scabies_images": int((df_all["label"] == "NON-SCABIES").sum()),
        }
    )
    dataset_overview = pd.DataFrame(overview_rows)

    return df_final, dataset_overview, split_summary, disease_bal, retention, fold_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "full"], default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    mode = args.mode or config["mode"]
    raw_dir = ROOT / "data" / "raw" / mode
    out_dir = args.out_dir or (ROOT / "data" / "processed" / mode)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(int(config["seed"]))
    df_all, meta_info = build_index(raw_dir, config)
    (
        df_final,
        dataset_overview,
        split_summary,
        disease_bal,
        retention,
        fold_diagnostics,
    ) = split_and_balance(df_all, config)

    df_final.to_csv(out_dir / "split_manifest.csv", index=False)
    df_all.to_csv(out_dir / "raw_index.csv", index=False)
    dataset_overview.to_csv(out_dir / "dataset_overview.tsv", sep="\t", index=False)
    split_summary.to_csv(out_dir / "split_before_after.tsv", sep="\t", index=False)
    disease_bal.to_csv(out_dir / "disease_balancing.tsv", sep="\t", index=False)
    retention.to_csv(out_dir / "retention_summary.tsv", sep="\t", index=False)
    fold_diagnostics.to_csv(out_dir / "fold_diagnostics.tsv", sep="\t", index=False)

    print(
        f"[{mode}] Indexed {len(df_all)} images ({df_all['group'].nunique()} patients; "
        f"SkinDisNet meta={meta_info['skindisnet_meta_rows']}, "
        f"SCAB meta={meta_info['scab_meta_rows']})."
    )
    print(f"[{mode}] Exported balanced manifest ({len(df_final)} images, 0% leakage) to {out_dir}")
    print(pd.crosstab(df_final["split"], df_final["label"], margins=True))


if __name__ == "__main__":
    main()
