# data/raw

Input image datasets exactly as generated (`demo/`) or downloaded from Mendeley
Data (`full/`).

- **Never edit files here.** Fix any preprocessing or labeling issues in code
  and write outputs to `data/processed/`.
- Nothing in this folder except this `README.md` is committed to Git.
- Populate and verify files using:
  - `pixi run get-data` (synthetic `demo/` dataset, verified against `metadata/checksums-demo.sha256`, set read-only)
  - `pixi run get-full-data` (real public datasets from Mendeley Data, verified against `metadata/checksums-full.sha256`, extracted selectively and set read-only)
- If you already downloaded `SkinDisNet_2.zip` and `SCAB_original.zip` locally,
  pass `--local-archive-dir /path/to/folder` to `scripts/get_data.py full` to
  reuse and verify them without re-downloading.
