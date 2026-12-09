"""Measure the simulation throughput of the benchmark tasks with 1024 envs."""

import sys
import time

import jax
import jax.numpy as jnp
from common import ENV_OVERRIDES
from mujoco_playground import registry
from mujoco_playground._src.wrapper import wrap_for_brax_training

for name in sys.argv[1:]:
    cfg = registry.get_default_config(name)
    cfg.impl = ENV_OVERRIDES[name]["impl"]
    env = wrap_for_brax_training(
        registry.load(name, config=cfg),
        episode_length=cfg.episode_length,
        action_repeat=cfg.action_repeat,
    )
    n = 1024
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    s = reset(jax.random.split(jax.random.PRNGKey(0), n))
    a = jnp.zeros((n, env.action_size))
    s = step(s, a)
    jax.block_until_ready(s.obs)
    t = time.time()
    T = 200
    for _ in range(T):
        s = step(s, a)
    jax.block_until_ready(s.obs)
    dt = time.time() - t
    print(
        name,
        "impl",
        cfg.get("impl"),
        f"{T*n/dt:,.0f} steps/s, {dt/T*1e3:.2f} ms/vec-step",
        flush=True,
    )
