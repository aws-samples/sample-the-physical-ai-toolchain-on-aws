# Genesis World headless training image for AWS Batch (Unitree G1, RSL-RL PPO).
# Build and push: ./build-genesis-image.sh
# The PyTorch cu128 wheel bundles the CUDA runtime; the GPU driver comes from the host
# through the NVIDIA container runtime, so a plain Ubuntu base from Amazon ECR Public is
# enough and avoids Docker Hub pull limits in CodeBuild.
FROM public.ecr.aws/ubuntu/ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYOPENGL_PLATFORM=egl \
    PYTHONUNBUFFERED=1 \
    GENESIS_HOME=/opt/genesis \
    G1_MJCF=/opt/genesis/assets/unitree_g1/g1.xml \
    G1_HANDS_MJCF=/opt/genesis/assets/unitree_g1/g1_with_hands.xml \
    PATH=/opt/genesis/.venv/bin:/root/.local/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git python3.12 \
        libgl1 libegl1 libglu1-mesa libglib2.0-0 libxrender1 libxext6 libsm6 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /opt/genesis
COPY requirements.txt fetch-g1-assets.sh ./
RUN uv venv --python /usr/bin/python3.12 /opt/genesis/.venv \
    && uv pip install --python /opt/genesis/.venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 \
    && uv pip install --python /opt/genesis/.venv/bin/python -r requirements.txt awscli \
    && bash fetch-g1-assets.sh /opt/genesis/assets

COPY g1_env.py g1_pick_env.py g1_scene.py g1_train.py g1_benchmark.py check_genesis.py batch-train.sh ./
RUN chmod +x batch-train.sh

ENTRYPOINT []
CMD ["/opt/genesis/batch-train.sh"]
