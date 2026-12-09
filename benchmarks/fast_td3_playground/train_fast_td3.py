"""Train FastTD3 (rl-blox) on a MuJoCo Playground task and record a curve.

The curve contains the mean return of deterministic evaluation episodes on
128 environments over collected transitions and training wall-clock time
(excluding evaluation).
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
from common import ENV_OVERRIDES, NUM_EVAL_ENVS, write_json

from rl_blox.algorithm.fast_td3 import create_fast_td3_state, train_fast_td3
from rl_blox.util.playground import (
    PlaygroundVectorEnv,
    make_playground_rollout,
)

# discount, n-step returns and value support for DM Control rewards in [0, 1]
_DMC = dict(gamma=0.99, n_steps=3, v_min=0.0, v_max=100.0)
PRESETS = {
    # hyperparameters of the original implementation (hyperparams.py:
    # MuJoCoPlaygroundArgs and per-task overrides; CartpoleSwingup and
    # WalkerRun have no override)
    "ref": {
        "CartpoleSwingup": dict(gamma=0.97, n_steps=1, v_min=-10.0, v_max=10.0),
        "WalkerRun": dict(gamma=0.97, n_steps=1, v_min=-10.0, v_max=10.0),
        "CheetahRun": dict(
            gamma=0.97,
            n_steps=3,
            v_min=-500.0,
            v_max=500.0,
            std_min=0.1,
            policy_noise=0.1,
        ),
    },
    # value support adapted to rewards in [0, 1], longer horizon, default
    # (small) noise for cartpole
    "tuned": {
        "CartpoleSwingup": dict(_DMC),
        "CheetahRun": dict(_DMC, std_min=0.1, policy_noise=0.1),
    },
    # "tuned" with the exploration and smoothing noise of the original DM
    # Control config (CheetahRunArgs) for all tasks
    "dmc": {
        env: dict(_DMC, std_min=0.1, policy_noise=0.1)
        for env in ("CartpoleSwingup", "CheetahRun", "WalkerRun")
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="CartpoleSwingup")
    parser.add_argument("--preset", default="tuned", choices=PRESETS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--total-timesteps", type=int, default=20_000_000)
    parser.add_argument("--num-updates", type=int, default=2)
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="bfloat16 computation in all linear layers",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=250,
        help="evaluation interval in vectorized steps",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    hp = dict(PRESETS[args.preset][args.env])
    state_keys = ("v_min", "v_max")
    state_kwargs = {k: hp.pop(k) for k in state_keys}

    overrides = ENV_OVERRIDES.get(args.env)
    envs = PlaygroundVectorEnv(
        args.env, args.num_envs, seed=args.seed, config_overrides=overrides
    )
    rollout = make_playground_rollout(args.env, NUM_EVAL_ENVS, overrides)

    state = create_fast_td3_state(
        envs,
        seed=args.seed,
        compute_dtype=jnp.bfloat16 if args.bf16 else jnp.float32,
        **state_kwargs,
    )

    curve = []
    t_start = time.time()
    eval_time = [0.0]
    eval_key = [jax.random.PRNGKey(args.seed + 1000)]

    def callback(global_step, policy):
        t = time.time()
        eval_key[0], key = jax.random.split(eval_key[0])
        returns = np.asarray(rollout(policy, key))
        eval_time[0] += time.time() - t
        wall = time.time() - t_start
        curve.append(
            dict(
                step=int(global_step),
                walltime=wall - eval_time[0],
                walltime_total=wall,
                eval_return=float(returns.mean()),
                eval_return_std=float(returns.std()),
            )
        )
        print(
            f"step {global_step:>10d}  train time {wall - eval_time[0]:7.1f}s"
            f"  eval return {returns.mean():8.2f}",
            flush=True,
        )
        write_json(args.out, dict(config=config, curve=curve))

    config = dict(
        algorithm="FastTD3",
        env=args.env,
        preset=args.preset,
        seed=args.seed,
        num_envs=args.num_envs,
        total_timesteps=args.total_timesteps,
        num_updates=args.num_updates,
        bf16=args.bf16,
        device=str(jax.devices()[0].device_kind),
        **hp,
        **state_kwargs,
    )
    callback(0, state.policy)
    train_fast_td3(
        envs,
        *state,
        seed=args.seed,
        total_timesteps=args.total_timesteps,
        num_updates=args.num_updates,
        callback=callback,
        callback_interval=args.eval_every,
        progress_bar=False,
        **hp,
    )
    write_json(args.out, dict(config=config, curve=curve, finished=True))


if __name__ == "__main__":
    main()
