"""FastTD3 on a massively parallel MuJoCo Playground task.

Requires the JAX version of MuJoCo Playground:
pip install playground==0.2.0
"""

import jax

from rl_blox.algorithm.fast_td3 import create_fast_td3_state, train_fast_td3
from rl_blox.logging.logger import StdoutLogger
from rl_blox.util.playground import (
    PlaygroundVectorEnv,
    make_playground_rollout,
)

env_name = "CartpoleSwingup"
env_config = {"impl": "jax"}  # MJX in pure JAX is fastest for cartpole
seed = 0

envs = PlaygroundVectorEnv(
    env_name, num_envs=1024, seed=seed, config_overrides=env_config
)
fast_td3_state = create_fast_td3_state(envs, v_min=0.0, v_max=100.0, seed=seed)

rollout = make_playground_rollout(env_name, 128, env_config)


def evaluate(global_step, policy):
    returns = rollout(policy, jax.random.PRNGKey(global_step))
    print(f"step {global_step}: eval return {float(returns.mean()):.1f}")


result = train_fast_td3(
    envs,
    *fast_td3_state,
    seed=seed,
    total_timesteps=10_000_000,
    gamma=0.99,
    n_steps=3,
    logger=StdoutLogger(),
    log_interval=500,
    callback=evaluate,
    callback_interval=1000,
)
