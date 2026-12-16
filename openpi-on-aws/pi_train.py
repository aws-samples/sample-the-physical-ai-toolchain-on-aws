"""Run openpi's norm-stats and training scripts with the configs registered in pi_config.py.

Usage:
  python pi_train.py norm-stats <config-name>
  python pi_train.py train <config-name> --exp-name <name> [other openpi train flags]
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.environ.get("OPENPI_HOME", "/opt/openpi"), "scripts"))

import pi_config  # noqa: E402,F401 - registers the configs
from openpi.training import config as _config  # noqa: E402


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("norm-stats", "train"):
        sys.exit(__doc__)
    mode = sys.argv.pop(1)
    start = time.time()
    if mode == "norm-stats":
        import compute_norm_stats

        compute_norm_stats.main(sys.argv[1])
        print(f"Norm stats complete in {time.time() - start:.1f} s", flush=True)
    else:
        import train

        train.main(_config.cli())
        print(f"Training complete in {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
