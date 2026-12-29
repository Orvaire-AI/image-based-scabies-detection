# notebooks

Notebooks are kept strictly for exploration and cloud-GPU launching; all
reusable preprocessing, modeling, and evaluation code lives in `scripts/`.
Outputs are always cleared before committing (`jupyter nbconvert --clear-output`).

- `explore-dataset.ipynb`: exploratory inspection of `split_manifest.csv`,
  patient anti-leakage verification, and sample image previews. Run with
  `pixi run jupyter lab` or test headless with:
  ```bash
  pixi run jupyter nbconvert --to html --execute notebooks/explore-dataset.ipynb --output /tmp/explore-dataset.html
  ```
- `run-full-colab.ipynb`: 5-cell thin launcher for running
  `pixi run -e gpu reproduce-full` on Google Colab with an NVIDIA L4 GPU.
