# config

All analysis settings live in `config.yaml`, rather than inside Python scripts
or notebooks:

- `mode`: `"demo"` (fast synthetic images for CI and laptop verification) or
  `"full"` (the full public SkinDisNet v2 + Scabies Benchmark 2.0 datasets).
- `sources`, `metadata_files`: relative dataset folder mappings and binary
  class labels (`SCABIES` vs `NON-SCABIES`).
- `split`: patient-level `StratifiedGroupKFold` fold counts and training-only
  1:1 balancing flags.
- `modes.demo` and `modes.full`: image resolution, pretrained weights, batch
  size, epoch counts, and early-stopping patience.
- `model`, `optimizer`, `evaluation`: Esteva et al. (2017) Inception-v3
  hyperparameters, RMSprop parameters, step-decay schedule, and decision
  threshold.

Changing a parameter in `config.yaml` automatically causes Snakemake to rerun
only the affected rules.
