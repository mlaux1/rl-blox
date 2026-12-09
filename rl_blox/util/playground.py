"""Vectorized MuJoCo Playground environments with a gymnasium interface.

Requires the JAX version of MuJoCo Playground (``pip install
playground==0.2.0``).
"""

from functools import partial
from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np


class PlaygroundVectorEnv(gym.vector.VectorEnv):
    """MuJoCo Playground environment, vectorized on a JAX device.

    The environments are simulated with ``jax.vmap``. Observations, rewards,
    and flags are JAX arrays that stay on the device. The environment follows
    gymnasium's ``SAME_STEP`` autoreset mode: when an episode ends, ``step``
    returns the first observation of the next episode and stores the final
    observation in ``info["final_obs"]`` (dense array, one row per
    environment, mask in ``info["_final_obs"]``). Episodes are truncated after
    ``episode_length`` steps.

    ``metadata["jax"]`` is True, which tells algorithms that actions can be
    passed as JAX arrays.

    Parameters
    ----------
    env_name : str
        Name of the environment in ``mujoco_playground.registry``.

    num_envs : int
        Number of parallel environments.

    seed : int, optional
        Seed for resets.

    config_overrides : dict, optional
        Overrides for the environment's default config, e.g.,
        ``{"impl": "jax"}`` to select the MJX implementation.

    episode_length : int, optional
        Maximum number of steps per episode. Default: from the env config.

    obs_limit : float, optional
        The simulation of an environment counts as unstable if an observation
        or reward is not finite or an observation component exceeds this
        absolute value. Its episode terminates with reward 0, the final
        observation is replaced by the last stable observation, and
        ``info["unstable"]`` marks it. Without this, MuJoCo's NaN states, e.g.,
        of HumanoidWalk under a learning policy, reach the replay buffer and
        make all networks NaN. Set to None to only check for non-finite values.

    warp_warnings : bool, optional
        Print MuJoCo Warp's warnings about overflows of solver iterations and
        buffers. They are printed by every affected step and can produce
        gigabytes of logs during training.
    """

    metadata = {
        "autoreset_mode": gym.vector.AutoresetMode.SAME_STEP,
        "jax": True,
    }

    def __init__(
        self,
        env_name: str,
        num_envs: int,
        seed: int = 0,
        config_overrides: dict[str, Any] | None = None,
        episode_length: int | None = None,
        obs_limit: float | None = 1e4,
        warp_warnings: bool = False,
    ):
        from mujoco_playground import registry

        config = registry.get_default_config(env_name)
        if config_overrides is not None:
            for k, v in config_overrides.items():
                config[k] = v
        self.env = registry.load(env_name, config=config)
        if not warp_warnings:
            _disable_warp_warnings(self.env)
        self.obs_limit = obs_limit
        if not isinstance(self.env.observation_size, int):
            raise NotImplementedError(
                "Only environments with array observations are supported."
            )
        self.env_name = env_name
        self.num_envs = num_envs
        self.episode_length = (
            config.episode_length if episode_length is None else episode_length
        )

        n_obs = self.env.observation_size
        n_act = self.env.action_size
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (n_obs,), np.float32
        )
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, (n_act,), np.float32
        )
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (num_envs, n_obs), np.float32
        )
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, (num_envs, n_act), np.float32
        )

        self._reset_fn = jax.jit(partial(_reset, self.env, num_envs))
        self._step_fn = jax.jit(
            partial(_step, self.env, num_envs, self.episode_length, obs_limit),
        )
        self._key = jax.random.PRNGKey(seed)
        self._state = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._key = jax.random.PRNGKey(seed)
        self._key, key = jax.random.split(self._key)
        self._state = self._reset_fn(key)
        return self._state[0].obs, {}

    def step(self, actions):
        self._state, out = self._step_fn(self._state, jnp.asarray(actions))
        obs, reward, terminated, truncated, final_obs, unstable = out
        info = {
            "final_obs": final_obs,
            "_final_obs": terminated | truncated,
            "unstable": unstable,
        }
        return obs, reward, terminated, truncated, info


def _reset(env, num_envs, key):
    key, reset_key = jax.random.split(key)
    env_state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))
    steps = jnp.zeros(num_envs, dtype=jnp.int32)
    return env_state, steps, key


def _disable_warp_warnings(env):
    """Turn off overflow warnings of MuJoCo Warp, no-op for other impls."""
    model = env.mjx_model
    impl = getattr(model.opt, "_impl", None)
    if impl is None or not hasattr(impl, "warn_overflow"):
        return
    env._mjx_model = model.replace(
        opt=model.opt.replace(_impl=impl.replace(warn_overflow=0))
    )


def _unstable(obs, reward, obs_limit):
    """Environments with a diverged simulation."""
    unstable = ~jnp.all(jnp.isfinite(obs), axis=-1) | ~jnp.isfinite(reward)
    if obs_limit is not None:
        unstable = unstable | jnp.any(jnp.abs(obs) > obs_limit, axis=-1)
    return unstable


def _step(env, num_envs, episode_length, obs_limit, state, actions):
    env_state, steps, key = state
    last_obs = env_state.obs
    env_state = jax.vmap(env.step)(env_state, actions)
    steps = steps + 1
    unstable = _unstable(env_state.obs, env_state.reward, obs_limit)
    terminated = (env_state.done > 0.5) | unstable
    truncated = (steps >= episode_length) & ~terminated
    done = terminated | truncated
    final_obs = jnp.where(unstable[:, None], last_obs, env_state.obs)
    reward = jnp.where(unstable, 0.0, env_state.reward)

    key, reset_key = jax.random.split(key)

    def reset_done(env_state):
        new_state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))

        def select(new, old):
            if old.ndim == 0 or old.shape[0] != num_envs:
                # shared buffers of MuJoCo Warp are not per environment
                return old
            mask = done.reshape(done.shape + (1,) * (old.ndim - 1))
            return jnp.where(mask, new, old)

        return jax.tree.map(select, new_state, env_state)

    env_state = jax.lax.cond(jnp.any(done), reset_done, lambda s: s, env_state)
    steps = jnp.where(done, 0, steps)
    return (env_state, steps, key), (
        env_state.obs,
        reward,
        terminated,
        truncated,
        final_obs,
        unstable,
    )


def make_playground_rollout(
    env_name: str,
    num_envs: int,
    config_overrides: dict[str, Any] | None = None,
    episode_length: int | None = None,
    obs_limit: float | None = 1e4,
    warp_warnings: bool = False,
):
    """Create a function that evaluates a policy for one episode per env.

    Parameters
    ----------
    env_name : str
        Name of the environment in ``mujoco_playground.registry``.

    num_envs : int
        Number of parallel episodes.

    config_overrides : dict, optional
        Overrides for the environment's default config.

    episode_length : int, optional
        Number of steps per episode. Default: from the env config.

    obs_limit : float, optional
        An episode ends without further rewards when its simulation becomes
        unstable (see :class:`PlaygroundVectorEnv`).

    warp_warnings : bool, optional
        Print MuJoCo Warp's overflow warnings.

    Returns
    -------
    rollout : callable
        ``rollout(policy, key) -> returns`` where ``policy`` is an
        ``nnx.Module`` that maps a batch of observations to a batch of actions
        in [-1, 1], ``key`` is a legacy PRNG key (``jax.random.PRNGKey``),
        and ``returns`` has shape (num_envs,). Episodes that terminate early
        stop accumulating rewards.
    """
    from flax import nnx
    from mujoco_playground import registry

    config = registry.get_default_config(env_name)
    if config_overrides is not None:
        for k, v in config_overrides.items():
            config[k] = v
    env = registry.load(env_name, config=config)
    if not warp_warnings:
        _disable_warp_warnings(env)
    if episode_length is None:
        episode_length = config.episode_length

    reset = jax.jit(
        lambda key: jax.vmap(env.reset)(jax.random.split(key, num_envs))
    )

    @nnx.jit
    def step(policy, env_state, ret, alive):
        env_state = jax.vmap(env.step)(env_state, policy(env_state.obs))
        unstable = _unstable(env_state.obs, env_state.reward, obs_limit)
        alive = alive * (1.0 - unstable)
        ret = ret + jnp.where(alive > 0.0, env_state.reward, 0.0)
        alive = alive * (1.0 - env_state.done)
        return env_state, ret, alive

    def rollout(policy, key):
        env_state = reset(key)
        ret = jnp.zeros(num_envs)
        alive = jnp.ones(num_envs)
        for _ in range(episode_length):
            env_state, ret, alive = step(policy, env_state, ret, alive)
        return ret

    return rollout
