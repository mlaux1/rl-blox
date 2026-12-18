from collections import namedtuple
from functools import partial

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from tqdm.rich import tqdm

from ..blox.function_approximator.mlp import MLP
from ..blox.function_approximator.policy_head import StochasticPolicyBase
from ..blox.gae import compute_gae
from ..blox.losses import stochastic_policy_gradient_pseudo_loss
from ..blox.replay_buffer import ReplayBuffer
from ..blox.rollout import (
    next_observation_before_reset,
    require_same_step_autoreset,
)
from ..blox.state_value import critic_values
from ..logging.logger import LoggerBase
from .reinforce import train_value_function


def collect_trajectories(
    envs: gym.vector.VectorEnv,
    policy: StochasticPolicyBase,
    key: jnp.ndarray,
    last_observation: jnp.ndarray,
    steps_per_update: int,
    logger: LoggerBase | None = None,
    global_step: int = 0,
) -> tuple[ReplayBuffer, jnp.ndarray, int, list[float]]:
    """
    Collects a batch of trajectories from vectorized environments.

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        Vectorized environment with the SAME_STEP autoreset mode.
    policy : StochasticPolicyBase
        Policy used for sampling actions.
    key : jnp.ndarray
        JAX random key for action sampling.
    last_observation : jnp.ndarray
        The observation from the previous step (or reset) to start rolling out
        from. Shape: (Num_Envs, Obs_Dim).
    steps_per_update : int
        Number of steps to run per environment. Total samples collected will be
        steps_per_update * num_envs.
    logger : LoggerBase | None, optional
        Logger to record episodic returns.
    global_step : int, optional
        Current global step count for logging alignment.

    Returns
    -------
    rollout_buffer : ReplayBuffer
        The replay buffer containing the batch of data. Keys: 'obs',
        'actions', 'rewards', 'next_obs', 'terminations', 'truncations'.
        At the end of an episode, 'next_obs' is its last observation, not the
        first observation of the next episode.
    last_observation : jnp.ndarray
        The observation after the rollout, to continue from.
    global_step : int
        The updated global step count.
    episodic_returns : list[float]
        A list of returns for all episodes that finished during this collection
        window.
    """
    episodic_returns = []

    rollout_buffer = ReplayBuffer(
        buffer_size=steps_per_update,
        keys=[
            "obs",
            "actions",
            "rewards",
            "next_obs",
            "terminations",
            "truncations",
        ],
        dtypes=[float, float, float, float, int, int],
    )

    obs = last_observation
    num_envs = envs.num_envs
    rng = key

    for _ in range(steps_per_update):
        rng, subkey = jax.random.split(rng)

        action = np.array(policy.sample(obs, subkey))

        next_obs, reward, terminated, truncated, infos = envs.step(action)

        if "episode" in infos and "_episode" in infos:
            finished_mask = infos["_episode"]
            if np.any(finished_mask):
                new_returns = infos["episode"]["r"][finished_mask]
                episodic_returns.extend(new_returns)

                if logger is not None:
                    for ret in new_returns:
                        logger.record_stat("return", ret, step=global_step)
                        logger.start_new_episode()

        rollout_buffer.add_sample(
            obs=obs,
            actions=action,
            rewards=reward,
            next_obs=next_observation_before_reset(next_obs, infos),
            terminations=terminated,
            truncations=truncated,
        )

        obs = next_obs
        global_step += num_envs

    return rollout_buffer, jnp.array(obs), global_step, episodic_returns


def train_a2c(
    envs: gym.vector.VectorEnv,
    policy: StochasticPolicyBase,
    policy_optimizer: nnx.Optimizer,
    value_function: MLP,
    value_function_optimizer: nnx.Optimizer,
    seed: int = 0,
    policy_gradient_steps: int = 1,
    value_gradient_steps: int = 1,
    total_timesteps: int = 1_000_000,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    steps_per_update: int = 5,
    log_frequency: int = 20_000,
    logger: LoggerBase | None = None,
    progress_bar: bool = True,
) -> tuple[StochasticPolicyBase, nnx.Optimizer, nnx.Module, nnx.Optimizer]:
    """
    Train Advantage Actor-Critic (A2C) with Vectorized Environments.

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        The vectorized environment. It has to use the SAME_STEP autoreset
        mode.

    policy : nnx.Module
        Probabilistic policy network. Maps observations to probability
        distribution over actions.

    policy_optimizer : nnx.Optimizer
        Optimizer for policy network.

    value_function : nnx.Module
        Value network. Maps observations to expected returns of shape
        (n_samples, 1).

    value_function_optimizer : nnx.Optimizer
        Optimizer for value function network.

    seed : int, optional
        Seed for random number generation.

    policy_gradient_steps : int, optional
        Number of gradient descent steps per data batch for the policy.

    value_gradient_steps : int, optional
        Number of gradient descent steps per data batch for the value function.

    total_timesteps : int
        Total environment steps to train for (across all environments).

    gamma : float, optional
        Discount factor for rewards.

    gae_lambda : float, optional
        Smoothing factor for GAE (bias-variance trade-off).

    steps_per_update : int, optional
        Number of steps to collect per environment before performing an update
        (n-step lookahead).

    log_frequency : int, optional
        Frequency (in timesteps) to print stats to stdout.

    logger : LoggerBase, optional
        Experiment logger.

    progress_bar : bool, optional
        Flag to enable/disable the tqdm progressbar.

    Returns
    -------
    policy : StochasticPolicyBase
        Final policy.

    policy_optimizer : nnx.Optimizer
        Optimizer for policy network.

    value_function : nnx.Module
        Value function.

    value_function_optimizer : nnx.Optimizer
        Optimizer for value function.

    Raises
    ------
    ValueError
        If the vectorized environment doesn't use the SAME_STEP autoreset
        mode.
    """
    require_same_step_autoreset(envs)

    key = jax.random.key(seed)

    last_obs, _ = envs.reset(seed=seed)
    last_obs = jnp.array(last_obs)

    global_step = 0
    last_log_step = 0

    return_buffer = ReplayBuffer(
        buffer_size=100, keys=["episode_return"], dtypes=[float]
    )

    p_loss, v_loss = 0.0, 0.0

    progress = tqdm(total=total_timesteps, disable=not progress_bar)

    while global_step < total_timesteps:
        key, col_key = jax.random.split(key)

        rollout_buffer, last_obs, global_step, episodic_returns = (
            collect_trajectories(
                envs,
                policy,
                col_key,
                last_obs,
                steps_per_update,
                logger,
                global_step,
            )
        )

        for ret in episodic_returns:
            return_buffer.add_sample(**{"episode_return": ret})

        steps_collected = steps_per_update * envs.num_envs
        progress.update(steps_collected)

        observations, actions, advantages, returns = prepare_a2c_batch(
            rollout_buffer,
            value_function,
            envs.single_action_space,
            gamma,
            gae_lambda,
        )

        p_loss = train_policy_a2c(
            policy,
            policy_optimizer,
            policy_gradient_steps,
            observations,
            actions,
            advantages,
        )

        v_loss = train_value_function(
            value_function,
            value_function_optimizer,
            value_gradient_steps,
            observations,
            returns,
        )

        if logger is not None:
            logger.record_stat("policy_loss", p_loss, step=global_step)
            logger.record_stat("value_loss", v_loss, step=global_step)
            if global_step % (steps_collected * 10) == 0:
                logger.record_epoch("policy", policy)
                logger.record_epoch("value_function", value_function)

        if (
            log_frequency is not None
            and (global_step - last_log_step) >= log_frequency
        ):
            if len(return_buffer) > 0:
                avg_return = np.mean(
                    return_buffer.buffer["episode_return"][: len(return_buffer)]
                )
            else:
                avg_return = 0.0

            tqdm.write(
                f"Step: {global_step} | "
                f"Avg Return (last 100): {avg_return:.2f} | "
                f"P_Loss: {p_loss:.3f} | "
                f"V_Loss: {v_loss:.3f}"
            )
            last_log_step = global_step

    progress.close()

    return namedtuple(
        "A2CResult",
        [
            "policy",
            "policy_optimizer",
            "value_function",
            "value_function_optimizer",
        ],
    )(policy, policy_optimizer, value_function, value_function_optimizer)


def prepare_a2c_batch(
    rollout_buffer: ReplayBuffer,
    value_function: nnx.Module,
    action_space: gym.spaces.Space,
    gamma: float,
    lmbda: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Computes GAE for vectorized data and flattens dimensions.

    The values of the next observations bootstrap the advantages of
    truncated episodes and of the last step.

    Parameters
    ----------
    rollout_buffer : ReplayBuffer
        The buffer containing the batch of experience.
    value_function : nnx.Module
        The critic network to estimate values. It maps observations to values
        of shape (n_samples, 1).
    action_space : gym.spaces.Space
        The action space.
    gamma : float
        Discount factor.
    lmbda : float
        GAE smoothing parameter.

    Returns
    -------
    observations : jnp.ndarray
        Flattened observations (Time * Num_Envs, Features).
    actions : jnp.ndarray
        Flattened actions (Time * Num_Envs, Action_Dim).
    advantages : jnp.ndarray
        Flattened advantage estimates (Time * Num_Envs,).
    returns : jnp.ndarray
        Flattened return targets (Time * Num_Envs,).
    """
    obs = jnp.asarray(rollout_buffer.buffer["obs"])
    actions = jnp.asarray(rollout_buffer.buffer["actions"])
    rewards = jnp.asarray(rollout_buffer.buffer["rewards"])
    next_obs = jnp.asarray(rollout_buffer.buffer["next_obs"])
    terminations = jnp.asarray(rollout_buffer.buffer["terminations"])
    truncations = jnp.asarray(rollout_buffer.buffer["truncations"])

    T, N = obs.shape[:2]

    flat_obs = obs.reshape(-1, *obs.shape[2:])

    values = critic_values(value_function, flat_obs).reshape(T, N)
    next_values = critic_values(
        value_function, next_obs.reshape(-1, *next_obs.shape[2:])
    ).reshape(T, N)

    def get_gae_for_env(rewards, vals, next_val, terms, truncs):
        return compute_gae(rewards, vals, next_val, terms, truncs, gamma, lmbda)

    gae_result = jax.vmap(get_gae_for_env, in_axes=(1, 1, 1, 1, 1))(
        rewards, values, next_values, terminations, truncations
    )

    advantages = gae_result.advantages.T
    returns = gae_result.returns.T

    flat_observations = flat_obs
    flat_actions = actions.reshape(-1, *actions.shape[2:])
    flat_advantages = advantages.reshape(-1)
    flat_returns = returns.reshape(-1)

    if isinstance(action_space, gym.spaces.Discrete):
        flat_actions -= action_space.start

    return flat_observations, flat_actions, flat_advantages, flat_returns


def a2c_policy_gradient(
    policy: StochasticPolicyBase,
    observations: jnp.ndarray,
    actions: jnp.ndarray,
    advantages: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    A2C policy gradient loss.

    Parameters
    ----------
    policy
        Probabilistic policy network.
    observations
        Batch of observations.
    actions
        Batch of actions taken.
    advantages
        Advantage estimates.

    Returns
    -------
    loss
        A2C policy gradient pseudo loss.
    grad
        Gradients for the policy parameters.
    """
    return nnx.value_and_grad(
        stochastic_policy_gradient_pseudo_loss, argnums=3
    )(observations, actions, advantages, policy)


@partial(nnx.jit, static_argnames=["policy_gradient_steps"])
def train_policy_a2c(
    policy,
    policy_optimizer,
    policy_gradient_steps,
    observations,
    actions,
    advantages,
):
    adv_mean = jnp.mean(advantages)
    adv_std = jnp.std(advantages) + 1e-8
    normalized_advantages = (advantages - adv_mean) / adv_std

    p_loss = 0.0
    for _ in range(policy_gradient_steps):
        p_loss, p_grad = a2c_policy_gradient(
            policy,
            observations,
            actions,
            normalized_advantages,
        )
        policy_optimizer.update(policy, p_grad)
    return p_loss
