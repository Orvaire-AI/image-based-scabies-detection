# Project structure

| Folder | What goes in it | Rule |
|--------|-----------------|------|
| `data/raw/` | Synthetic `demo/` data (`pixi run get-data`) and downloaded public Mendeley archives/images in `full/` (`pixi run get-full-data`) | Read-only, never edited, not committed |
| `data/processed/` | Patient-grouped `split_manifest.csv` and dataset summary TSV tables | Rebuilt by Snakemake, not committed |
| `metadata/` | Data provenance (`sources.tsv`), SHA-256 checksums, and data dictionary | Committed |
| `config/` | All pipeline and model settings (`config.yaml`) | Committed |
| `scripts/` | Modular data, preprocessing, training, evaluation, and verification scripts | Committed |
| `workflow/` | `Snakefile` connecting preprocessing, training, and evaluation | Committed |
| `notebooks/` | Exploratory notebook (`explore-dataset.ipynb`) and Colab L4 launcher (`run-full-colab.ipynb`), outputs cleared | Committed |
| `reports/` | Quarto report source (`scabies-report.qmd`) and `references.bib` | Source committed; rendered HTML/PDF not committed |
| `results/` | Trained `best_model.keras`, training logs, predictions, metrics, curves | Rebuilt by workflow, not committed |
| `docs/` | This file, `decisions.md`, `software-versions.txt`, `rulegraph.svg` | Committed |
| `envs/` | Notes / optional conda environment exports | Committed |
| `containers/` | `Dockerfile` (CPU & GPU) and `apptainer.def`, built from `pixi.lock` | Committed |
| `.github/workflows/` | Automated clean-clone `Reproduce` GitHub Action | Committed |
