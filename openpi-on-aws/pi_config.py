"""Training configs for openpi on AWS.

Importing this module registers `pi05_libero_lora` with openpi's config registry, so openpi's
own scripts (norm stats, training, policy server) accept it by name.

`pi05_libero_lora` is openpi's `pi05_libero` recipe (pi0.5 base checkpoint, LIBERO Franka Panda
dataset, action horizon 10) with low-rank adaptation (LoRA) on the PaliGemma backbone and the
action expert, so it fits on one 48 GB NVIDIA L40S. Full fine-tuning needs more than 70 GB.
"""

import dataclasses
import os

from openpi.models import pi0_config
from openpi.training import config as _config

_LORA_MODEL = pi0_config.Pi0Config(
    pi05=True,
    action_horizon=10,
    discrete_state_input=False,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
)

PI05_LIBERO_LORA = dataclasses.replace(
    _config.get_config("pi05_libero"),
    name="pi05_libero_lora",
    model=_LORA_MODEL,
    freeze_filter=_LORA_MODEL.get_freeze_filter(),
    # openpi turns EMA off for its LoRA recipes.
    ema_decay=None,
    batch_size=int(os.environ.get("BATCH_SIZE", "32")),
    num_workers=int(os.environ.get("NUM_WORKERS", "8")),
    save_interval=int(os.environ.get("SAVE_INTERVAL", "5000")),
    keep_period=int(os.environ.get("SAVE_INTERVAL", "5000")),
    wandb_enabled=False,
    pytorch_weight_path=None,
    assets_base_dir=os.environ.get("ASSETS_DIR", "./assets"),
    checkpoint_base_dir=os.environ.get("CHECKPOINT_DIR", "./checkpoints"),
)

for _cfg in (PI05_LIBERO_LORA,):
    _config._CONFIGS_DICT[_cfg.name] = _cfg  # noqa: SLF001 - openpi exposes no public registration hook
