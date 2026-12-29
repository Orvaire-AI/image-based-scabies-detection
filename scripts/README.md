# scripts

Reusable Python scripts called by Pixi tasks, Snakemake rules, and the Quarto report.
Always run them from the project root so relative paths resolve cleanly.

| Script | Role |
|--------|------|
| `make_demo_data.py` | Generates deterministic synthetic skin images and metadata for `mode=demo` |
| `get_data.py` | Generates `demo` data or downloads `full` public Mendeley datasets, verifies SHA-256 checksums, extracts selectively, and sets files read-only |
| `scabiesml.py` | Shared helpers: config loading, seeding, Inception-v3 model builder, `tf.data` loader, clinical metrics |
| `prepare_dataset.py` | Indexes raw images, runs two-stage patient-grouped `StratifiedGroupKFold`, balances training 1:1 by patient+location diversity, writes `split_manifest.csv` and summary TSVs |
| `train_model.py` | Two-stage Inception-v3 transfer learning (head warm-up + Esteva step-decay fine-tuning) |
| `evaluate_model.py` | Evaluates `best_model.keras` on the held-out test set and exports clinical metrics, per-source breakdown, and ROC/PR curves |
| `verify_pipeline.py` | Asserts 0% patient leakage, 1:1 training balance, path integrity, and metric consistency |
