# Container image of this project's software, built from pixi.lock, so the
# container and your laptop/cluster run identical packages.
#
# Adapted from Khan Lab CBIO7501 (MIT) and Pixi docs (BSD-3-Clause).
#
# Build CPU image (`default` environment):
#   docker build --platform linux/amd64 -f containers/Dockerfile \
#     --build-arg ENV_NAME=default -t image-based-scabies-detection:0.1.0 .
#
# Build NVIDIA CUDA GPU image (`gpu` environment):
#   docker build --platform linux/amd64 -f containers/Dockerfile \
#     --build-arg ENV_NAME=gpu -t image-based-scabies-detection:0.1.0-gpu .
#
# Run with the project folder mounted at /work:
#   docker run --rm -v "$PWD":/work -w /work image-based-scabies-detection:0.1.0 \
#     python --version

ARG PIXI_VERSION=0.87.0

FROM ghcr.io/prefix-dev/pixi:${PIXI_VERSION} AS build
ARG ENV_NAME=default
WORKDIR /opt/project
COPY pixi.toml pixi.lock ./
RUN pixi install --locked --environment ${ENV_NAME}
RUN pixi shell-hook --environment ${ENV_NAME} --shell bash > /shell-hook.sh \
 && printf '#!/bin/bash\n' > /entrypoint.sh \
 && cat /shell-hook.sh >> /entrypoint.sh \
 && printf 'exec "$@"\n' >> /entrypoint.sh

FROM ubuntu:24.04 AS production
ARG ENV_NAME=default
LABEL org.opencontainers.image.description="Software environment '${ENV_NAME}' of image-based-scabies-detection, built from pixi.lock"
COPY --from=build /opt/project/.pixi/envs/${ENV_NAME} /opt/project/.pixi/envs/${ENV_NAME}
COPY --from=build --chmod=0755 /entrypoint.sh /entrypoint.sh
ENV PATH=/opt/project/.pixi/envs/${ENV_NAME}/bin:$PATH
WORKDIR /work
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
