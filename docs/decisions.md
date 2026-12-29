# Decision log

Key methodological and engineering choices made while transforming the original
Colab notebooks into a reproducible pipeline following Khan Lab CBIO7501 (*The
Art of Reproducible Research*), and why.

- **2026-12-29 — Dual-mode execution (`demo` vs `full`):** Full training on
  SkinDisNet v2 + Scabies Benchmark 2.0 (1.5 GB of archives, 299×299
  Inception-v3 fine-tuning up to 150 epochs) requires a GPU (originally run on
  Google Colab NVIDIA L4) and cannot fit inside a CPU-only GitHub Actions
  runner. Following the dual-mode design of `cputomo/dental-admission-ml`,
  `pixi run reproduce` runs the complete Snakemake + Quarto pipeline in
  `mode=demo` using deterministic synthetic images (`scripts/make_demo_data.py`),
  while `pixi run reproduce-full` (or `pixi run -e gpu reproduce-full` on a
  Linux GPU host / Colab L4) downloads the real public Mendeley datasets,
  verifies SHA-256 checksums, and runs the full 299×299 training protocol.
- **2026-12-29 — Uncompressed BMP for `demo` images:** JPEG encoders can differ
  by a few bytes across libjpeg versions on Linux vs. macOS. Writing tiny 96×96
  uncompressed BMP images for `mode=demo` guarantees bit-for-bit identical
  SHA-256 checksums across platforms.
- **2026-12-29 — Selective extraction of `SkinDisNet_2.zip`:** The verified
  1.38 GB archive (`doi:10.17632/yj3md44hxg.2`) includes 11,970 pre-augmented
  images (`Augmented/`) that are intentionally excluded to avoid augmentation
  leakage across splits. `scripts/get_data.py full` verifies the full zip's
  SHA-256 and extracts only `Preprocessed/` (1,710 images) and
  `SkinDisNet_Metadata.csv`.
- **2026-12-29 — Manifest-based indexing instead of copying 1,721 images:**
  The original preparation notebook copied every split image into a duplicate
  folder tree (`Dataset_Balanced_*`). `scripts/prepare_dataset.py` instead
  writes project-relative `src_path` references into
  `data/processed/{mode}/split_manifest.csv`, avoiding redundant disk usage and
  eliminating folder-name drift between preparation and modeling.
- **2026-12-29 — Cleanup of unused `SCAB_metadata_CSV.csv` dependency:** The
  original notebook loaded `SCAB_metadata_CSV.csv` only to print its shape,
  while deriving SCAB patient IDs from filenames via `PAT_\d+`. `get_data.py full`
  still downloads and SHA-256 verifies `SCAB_metadata_CSV.csv` from Mendeley
  (`doi:10.17632/mg6sb9b8x4.1`) for full provenance, while `prepare_dataset.py`
  treats it as optional audit metadata so local archives without the CSV still
  index cleanly.
- **2026-12-29 — Patient-level anti-leakage split (`StratifiedGroupKFold`):**
  Multiple images per patient exist in both datasets (up to 37 images for one
  patient in the real pool). Splitting via two-stage `StratifiedGroupKFold`
  (7 folds -> test, 6 folds on remaining pool -> val/train) grouped by globally
  unique `group` (`SCAB_PAT_###`, `SKIN_P_###`) guarantees 0% patient leakage
  across train/val/test, enforced by assertions in `prepare_dataset.py`,
  `train_model.py`, and `verify_pipeline.py`.
- **2026-12-29 — Training-only 1:1 balancing prioritizing `patient|location`
  diversity:** Validation and test sets retain their natural class distribution.
  Only the training split is undersampled to 1:1 by preserving every
  `SCABorig_Healthy` image and ranking SkinDisNet NON-SCABIES images so the
  first image of every `patient|lesion_location` unit is kept before taking
  additional images from the same unit (retaining 100% of unique patients and
  100% of patient-location units on the full dataset).
- **2026-12-29 — Declared adaptations of Esteva et al. (2017) for small
  datasets:** Because the training pool (~1,126 images) is two orders of
  magnitude smaller than Esteva et al. (129,450 images), the pipeline: (1) uses
  a binary sigmoid head with binary cross-entropy, (2) warms up the head for 5
  epochs at `1e-3` with the backbone frozen before unfreezing for full
  fine-tuning at `1e-4`, (3) keeps Inception-v3 BatchNorm layers in inference
  mode (`backbone(x, training=False)`) to preserve ImageNet running statistics,
  (4) uses `fill_mode='reflect'` for ±180° rotation, and (5) applies early
  stopping on validation AUROC (patience 10).
- **2026-12-29 — GPU vs. CPU numerical variability:** Even with locked software
  (`pixi.lock`) and fixed seeds (`seed=42`), floating-point reductions across
  GPU architectures (NVIDIA L4 vs. A100 vs. CPU) can introduce small metric
  differences in single deep-learning runs. `config/config.yaml` exposes
  `deterministic_ops: true` for stricter determinism when needed, and every
  training run logs exact hardware and library versions in
  `results/{mode}/model/run_metadata.json` and the rendered Quarto report.
- **2026-12-29 — Separate licenses for code, text, and third-party data:**
  Because SkinDisNet v2 is licensed **CC BY-NC 4.0** (Non-Commercial) and
  Scabies Benchmark 2.0 is **CC BY 4.0**, raw images are never committed or
  re-licensed here. Repository code is MIT, report/documentation text is
  CC BY 4.0, and users obtain raw data directly from the original Mendeley DOIs.
- **2026-12-29 — Pin `scikit-learn = ">=1.6,<1.7"` for exact split
  reproducibility:** `StratifiedGroupKFold(shuffle=True)` changed its group
  permutation behavior in scikit-learn >= 1.7. Pinning `scikit-learn` to
  `1.6.x` in `pixi.toml` (locked at `1.6.1` in `pixi.lock`) ensures
  `scripts/prepare_dataset.py --mode full` reproduces the exact 100% identical
  patient-level train/val/test split (1,126 / 303 / 292 images across 585
  patients, 0% leakage) used to train the reference NVIDIA L4 model on Google
  Colab.
