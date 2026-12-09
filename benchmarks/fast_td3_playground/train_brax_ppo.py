"""Train the PPO baseline (Brax PPO with MuJoCo Playground's tuned
hyperparameters for the DM Control Suite) and record a curve.

Evaluation is deterministic on 128 environments, as for FastTD3.
"""

import argparse
import time

import jax
import jax.numpy as jnp


def _device_put_replicated(x, devices):
    """Replacement for jax.device_put_replicated, removed in JAX 0.12 but
    still used by Brax 0.14.2."""
    return jax.device_put(
        jax.tree.map(
            lambda a: jnp.broadcast_to(a, (len(devices),) + jnp.shape(a)), x
        ),
        devices[0],
    )


jax.device_put_replicated = _device_put_replicated

from brax.training.agents.ppo import train as ppo  # noqa: E402
from common import ENV_OVERRIDES, NUM_EVAL_ENVS, write_json  # noqa: E402
from mujoco_playground import registry, wrapper  # noqa: E402
from mujoco_playground.config import dm_control_suite_params  # noqa: E402

from rl_blox.util.playground import _disable_warp_warnings  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="CartpoleSwingup")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="default: Playground's tuned value (60M)",
    )
    parser.add_argument("--num-evals", type=int, default=41)
    parser.add_argument(
        "--lr-schedule",
        default=None,
        choices=[None, "ADAPTIVE_KL"],
        help="Brax learning rate schedule (default: none)",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env_config = registry.get_default_config(args.env)
    for k, v in ENV_OVERRIDES.get(args.env, {}).items():
        env_config[k] = v
    env = registry.load(args.env, config=env_config)
    # MuJoCo Warp prints a warning for every step that hits its solver
    # iteration limit, which produces gigabytes of logs on humanoids
    _disable_warp_warnings(env)

    params = dm_control_suite_params.brax_ppo_config(args.env)
    if args.total_timesteps is not None:
        params.num_timesteps = args.total_timesteps
    params.num_evals = args.num_evals
    params = params.to_dict()
    if args.lr_schedule is not None:
        params["learning_rate_schedule"] = args.lr_schedule
    params.pop("num_eval_envs", None)

    config = dict(
        algorithm="PPO (Brax)"
        + ("" if args.lr_schedule is None else f" {args.lr_schedule}"),
        env=args.env,
        seed=args.seed,
        device=str(jax.devices()[0].device_kind),
        **params,
    )
    curve = []
    t_start = time.time()

    def progress(step, metrics):
        wall = time.time() - t_start
        curve.append(
            dict(
                step=int(step),
                walltime=float(metrics.get("training/walltime", 0.0)),
                walltime_total=wall,
                eval_return=float(metrics["eval/episode_reward"]),
                eval_return_std=float(metrics["eval/episode_reward_std"]),
            )
        )
        print(
            f"step {step:>10d}  train time {curve[-1]['walltime']:7.1f}s"
            f"  eval return {curve[-1]['eval_return']:8.2f}",
            flush=True,
        )
        write_json(args.out, dict(config=config, curve=curve))

    ppo.train(
        environment=env,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        seed=args.seed,
        num_eval_envs=NUM_EVAL_ENVS,
        deterministic_eval=True,
        progress_fn=progress,
        **params,
    )
    write_json(args.out, dict(config=config, curve=curve, finished=True))


if __name__ == "__main__":
    main()
