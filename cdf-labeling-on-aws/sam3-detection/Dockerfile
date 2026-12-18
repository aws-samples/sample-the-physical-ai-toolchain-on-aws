# CDF detection-and-tracking stage image with Meta's native `sam3` package, for SAM 3.1.
# Built and pushed by ../build-cdf-labeling-image.sh as physical-ai/cdf-labeling:sam3-detection-<CDF_TAG>.
#
# NVIDIA's published nvcr.io/nvidia/cdf-detection-and-tracking-sam3-service:1.1.0 does not include
# the native package, so `--sam3-version sam3.1 --sam3-runtime native` fails with "Native SAM3
# runtime requires the Meta `sam3` package". This adds it the same way CDF's own Dockerfile does
# (services/detection_and_tracking_service/docker/Dockerfile, INSTALL_NATIVE_SAM3=1): pinned
# dependencies first, then sam3 at a pinned commit with --no-deps, because upstream pins numpy<2.
ARG CDF_TAG=1.1.0
FROM nvcr.io/nvidia/cdf-detection-and-tracking-sam3-service:${CDF_TAG}

ARG SAM3_GIT_REF=5dd401d1c5c1d5c3eedff06d41b77af824517619

USER root
# sam3 imports pkg_resources, whose vendored jaraco modules the NGC image's pruned venv no longer
# has, so a full setuptools that still ships pkg_resources goes in first.
RUN /app/.venv/bin/python -m pip install --no-cache-dir "setuptools>=70,<81" \
    && /app/.venv/bin/python -m pip install --no-cache-dir \
      "timm==1.0.17" "ftfy==6.1.1" "regex==2026.6.28" "iopath==0.1.10" \
      "tqdm==4.68.4" "huggingface_hub==1.23.0" \
    && /app/.venv/bin/python -m pip install --no-cache-dir --no-deps \
      "https://github.com/facebookresearch/sam3/archive/${SAM3_GIT_REF}.tar.gz" \
    && /app/.venv/bin/python -c "import sam3; from sam3 import build_sam3_predictor; print('native sam3 ok', sam3.__file__)"
USER ubuntu
