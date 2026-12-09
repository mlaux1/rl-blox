"""Shared settings of the FastTD3 vs. PPO benchmark on MuJoCo Playground."""

import json
import os

# MJX implementation per environment: the pure JAX version is fastest for
# cartpole, MuJoCo Warp for the cheetah (measured on an RTX A4000).
ENV_OVERRIDES = {
    "CartpoleSwingup": {"impl": "jax"},
    "CheetahRun": {"impl": "warp"},
    "WalkerRun": {"impl": "jax"},
}
NUM_EVAL_ENVS = 128


def write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)
