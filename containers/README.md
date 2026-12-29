# containers

Container recipes built directly from `pixi.lock`, guaranteeing that local
laptops, CI runners, Docker containers, and HPC Apptainer runs execute the
exact same package versions:

- `Dockerfile`: multi-stage build supporting both CPU (`--build-arg ENV_NAME=default`)
  and Linux NVIDIA GPU (`--build-arg ENV_NAME=gpu`) environments.
- `apptainer.def`: converts the published Docker image into an Apptainer `.sif`
  image for HPC clusters (run with `--nv` on GPU nodes).

## Quick commands

```bash
# Build CPU image
docker build --platform linux/amd64 -f containers/Dockerfile \
  --build-arg ENV_NAME=default -t image-based-scabies-detection:0.1.0 .

# Run the Snakemake pipeline inside the container
docker run --rm -v "$PWD":/work -w /work image-based-scabies-detection:0.1.0 \
  bash -c "python scripts/get_data.py demo && snakemake --cores 2 --config mode=demo && quarto render reports/scabies-report.qmd -P mode:demo"

# Build GPU image (for Linux hosts with NVIDIA Container Toolkit)
docker build --platform linux/amd64 -f containers/Dockerfile \
  --build-arg ENV_NAME=gpu -t image-based-scabies-detection:0.1.0-gpu .

# Build Apptainer image from local Docker image
apptainer build containers/image-based-scabies-detection.sif \
  docker-daemon://image-based-scabies-detection:0.1.0
```
