# openpi (Physical Intelligence pi0 / pi0.5) training image for AWS Batch.
# Build and push: ./build-openpi-image.sh
# JAX and PyTorch install their CUDA 12 runtimes as Python wheels; the GPU driver comes from the
# host through the NVIDIA container runtime, so a plain Ubuntu base from Amazon ECR Public is enough.
FROM public.ecr.aws/ubuntu/ubuntu:22.04

ARG OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/openpi/.venv \
    OPENPI_HOME=/opt/openpi \
    PATH=/opt/openpi/.venv/bin:/root/.local/bin:$PATH

COPY install-openpi.sh /tmp/install-openpi.sh
RUN OPENPI_COMMIT="$OPENPI_COMMIT" bash /tmp/install-openpi.sh

WORKDIR /opt/openpi

COPY pi_config.py pi_train.py batch-train.sh /opt/openpi-on-aws/
RUN chmod +x /opt/openpi-on-aws/batch-train.sh \
    && cd /opt/openpi-on-aws && python -c "import pi_config; print('registered', pi_config.PI05_LIBERO_LORA.name)"

ENTRYPOINT []
CMD ["/opt/openpi-on-aws/batch-train.sh"]
