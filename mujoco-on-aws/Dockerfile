# MuJoCo Warp headless training image for AWS Batch (Unitree G1 walking, RSL-RL PPO).
# Build and push: ./build-mujoco-image.sh
# PyTorch and Warp bundle their CUDA runtimes; the GPU driver comes from the host through the
# NVIDIA container runtime, so a plain Ubuntu base from Amazon ECR Public is enough.
FROM public.ecr.aws/ubuntu/ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl \
    MUJOCO_HOME=/opt/mujoco \
    G1_SCENE=/opt/mujoco/assets/unitree_g1/scene_mjx.xml \
    PATH=/opt/mujoco/.venv/bin:/root/.local/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git python3.12 libegl1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /opt/mujoco
COPY requirements.txt fetch-g1-assets.sh ./
RUN uv venv --python /usr/bin/python3.12 /opt/mujoco/.venv \
    && uv pip install --python /opt/mujoco/.venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 \
    && uv pip install --python /opt/mujoco/.venv/bin/python -r requirements.txt awscli \
    && bash fetch-g1-assets.sh /opt/mujoco/assets

COPY g1_env.py g1_train.py g1_benchmark.py check_mujoco.py batch-train.sh ./
RUN chmod +x batch-train.sh

ENTRYPOINT []
CMD ["/opt/mujoco/batch-train.sh"]
