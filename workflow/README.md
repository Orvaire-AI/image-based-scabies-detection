# workflow

`Snakefile` orchestrates the three analysis stages from `config/config.yaml`:

1. `prepare_dataset` (`scripts/prepare_dataset.py`)
2. `train_model` (`scripts/train_model.py`)
3. `evaluate_model` (`scripts/evaluate_model.py`)

Run through Pixi:

```bash
pixi run run-snakemake         # synthetic demo mode (CI / CPU)
pixi run run-snakemake-full    # full public datasets (GPU recommended)
pixi run rulegraph             # regenerate docs/rulegraph.svg
```
