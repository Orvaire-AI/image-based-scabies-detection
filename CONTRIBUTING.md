# Contributing

Contributions, bug reports, and reproducibility reports are welcome.

1. Open an issue describing the bug, question, or proposed improvement.
2. Fork the repository and create a descriptive feature branch from `main`
   (e.g., `fix/split-diagnostics` or `feat/gradcam-report`).
3. Keep all paths relative to the project root and keep settings in
   `config/config.yaml`.
4. Add or update dependencies with `pixi add` and commit `pixi.toml` and
   `pixi.lock` together.
5. Clear outputs from any edited Jupyter notebooks before committing.
6. Run `pixi run reproduce` and `pixi exec cffconvert --validate -i CITATION.cff`
   locally, ensure `git status` shows no unintended tracked changes, and open a
   Pull Request.
