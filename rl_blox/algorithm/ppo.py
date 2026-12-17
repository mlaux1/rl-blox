from collections import namedtuple
from functools import partial
from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from tqdm.rich import trange

from ..blox.function_approximator.policy_head import StochasticPolicyBase
from ..blox.gae import compute_gae
from ..blox.state_value import critic_values
from ..logging.logger import LoggerBase


def _final_observation(next_obs, info: dict):
    """Next observations with the final observation of finished episodes.

    With the ``SAME_STEP`` autoreset mode, ``next_obs`` contains the first
    observation of a new episode for environments that finished an episode.
    Their final observation is in ``info["final_obs"]``.
    """
    if "final_obs" not in info:
        return next_obs
    mask = np.asarray(info["_final_obs"])
    if not mask.any():
        return next_obs
    final_obs = info["final_obs"]
    if isinstance(final_obs, np.ndarray) and final_obs.dtype == object:
        true_next_obs = np.array(next_obs, copy=True)
        for i in np.flatnonzero(mask):
            true_next_obs[i] = final_obs[i]
        return jnp.asarray(true_next_obs)
    mask = jnp.asarray(mask).reshape((-1,) + (1,) * (jnp.ndim(next_obs) - 1))
    return jnp.where(mask, final_obs, next_obs)


def collect_trajectories(
    envs: gym.vector.VectorEnv,
    actor: StochasticPolicyBase,
    critic: nnx.Module,
    key: jnp.ndarray,
    batch_size: int = 64,
    logger: LoggerBase | None = None,
    last_observation=None,
    global_step: int = 0,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    Any,
    int,
]:
    """
    Run and collect `batch_size` steps of each environment.

    Actions from a continuous action space are clipped to its bounds before
    they are passed to the environments. The trajectories contain the
    sampled actions, so that their log probabilities are those of the
    policy.

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        The vectorized environment to interact with.
    actor : StochasticPolicyBase
        The actor network.
    critic : nnx.Module
        The critic network. It maps observations to values of shape
        (n_samples, 1).
    key : jnp.ndarray
        Random key.
    batch_size : int, optional
        Number of steps to collect per environment.
    logger : LoggerBase, optional
        Experiment Logger.
    last_observation : Any, optional
        Last observation produced by the environment. Used for running
        an environment over multiple calls of this function.
    global_step : int, optional
        Global step count

    Returns
    -------
    observation : jnp.ndarray, shape (batch_size, n_envs, ...)
        Array of observations.
    action : jnp.ndarray, shape (batch_size, n_envs, ...)
        Actions taken per step.
    reward : jnp.ndarray, shape (batch_size, n_envs)
        Array of rewards per step.
    terminated : jnp.ndarray, shape (batch_size, n_envs)
        Flags indicating episode termination per step.
    truncated : jnp.ndarray, shape (batch_size, n_envs)
        Flags indicating episode truncation per step.
    next_value : jnp.ndarray, shape (batch_size, n_envs)
        Array of predicted values for next steps per step. At the end of an
        episode, this is the value of its final observation.
    last_observation
        Last observation produced by the environment. Used for running
        an environment over multiple calls of this function.
    global_step : int, optional
        Global step count
    """

    observations, actions, rewards, terminated_arr, truncated_arr = [
        [] for _ in range(5)
    ]
    next_values = []
    obs = envs.reset()[0] if last_observation is None else last_observation

    action_space = envs.single_action_space
    subkeys = jax.random.split(key, batch_size)
    for i in range(batch_size):
        action = actor.sample(obs, subkeys[i])
        env_action = np.asarray(action)
        if isinstance(action_space, gym.spaces.Box):
            env_action = np.clip(
                env_action, action_space.low, action_space.high
            )
        next_obs, reward, terminated, truncated, info = envs.step(env_action)

        observations.append(obs)
        actions.append(action)
        rewards.append(reward)

        if logger is not None and "episode" in info:
            for ret, length, f in zip(
                info["episode"]["r"],
                info["episode"]["l"],
                info["_episode"],
                strict=True,
            ):
                if f:
                    global_step += int(length)
                    logger.record_stat("return", float(ret), step=global_step)
                    logger.start_new_episode()

        # bootstrap from the final observation, not from the first
        # observation of the next episode (SAME_STEP autoreset)
        next_value = critic_values(critic, _final_observation(next_obs, info))
        terminated_arr.append(terminated)
        truncated_arr.append(truncated)
        next_values.append(next_value)
        obs = next_obs

    return namedtuple(
        "PPO_Trajectory",
        [
            "observation",
            "action",
            "reward",
            "terminated",
            "truncated",
            "next_value",
            "last_observation",
            "global_step",
        ],
    )(
        jnp.stack(observations),
        jnp.stack(actions),
        jnp.asarray(np.stack(rewards)),
        jnp.asarray(np.stack(terminated_arr)),
        jnp.asarray(np.stack(truncated_arr)),
        jnp.stack(next_values),
        obs,
        global_step,
    )


def ppo_loss(
    actor: StochasticPolicyBase,
    critic: nnx.Module,
    old_logps: jnp.ndarray,
    observations: jnp.ndarray,
    actions: jnp.ndarray,
    advantages: jnp.ndarray,
    returns: jnp.ndarray,
    clip: float = 0.2,
) -> jnp.ndarray:
    """
    Calculate the PPO loss.

    Parameters
    ----------
    actor : StochasticPolicyBase
        The actor network.
    critic : nnx.Module
        The critic network. It maps observations to values of shape
        (n_samples, 1).
    old_logps : jnp.ndarray, shape (n_samples,)
        Log probabilities of actions calculated during rollout.
    observations : jnp.ndarray, shape (n_samples, ...)
        Batch of observations.
    actions : jnp.ndarray, shape (n_samples, ...)
        Actions taken in each observation.
    advantages : jnp.ndarray, shape (n_samples,)
        Estimated advantages for each action.
    returns : jnp.ndarray, shape (n_samples,)
        Computed returns.
    clip : float, optional
        Clipping range for the PPO objective.

    Returns
    -------
    loss : jnp.ndarray
        The computed PPO loss for the batch.
    """
    logps = actor.log_probability(observations, actions)
    ratios = jnp.exp(logps - old_logps)
    surrogate1 = ratios * advantages
    surrogate2 = jnp.clip(ratios, 1 - clip, 1 + clip) * advantages
    policy_loss = -jnp.mean(jnp.minimum(surrogate1, surrogate2))

    values = critic_values(critic, observations)
    value_loss = jnp.mean((returns - values) ** 2)

    return (
        policy_loss
        + 0.5 * value_loss
        - 0.01 * actor.entropy(observations).mean()
    )


@partial(nnx.jit, static_argnames="epochs")
def update_ppo(
    actor: StochasticPolicyBase,
    critic: nnx.Module,
    optimizer_actor: nnx.Optimizer,
    optimizer_critic: nnx.Optimizer,
    observation: jnp.ndarray,
    action: jnp.ndarray,
    reward: jnp.ndarray,
    terminated: jnp.ndarray,
    truncated: jnp.ndarray,
    next_value: jnp.ndarray,
    epochs: int = 1,
) -> jnp.ndarray:
    """Updates the PPO agent.

    The advantages are computed per environment. All arrays have the layout
    (n_steps, n_envs, ...) of :func:`collect_trajectories`.

    Arguments
    ---------
    actor : StochasticPolicyBase
        The actor network
    critic : nnx.Module
        The critic network. It maps observations to values of shape
        (n_samples, 1).
    observation : jnp.ndarray, shape (n_steps, n_envs, ...)
        Array of observations.
    action : jnp.ndarray, shape (n_steps, n_envs, ...)
        Actions taken per step.
    reward : jnp.ndarray, shape (n_steps, n_envs)
        Array of rewards per step.
    terminated : jnp.ndarray, shape (n_steps, n_envs)
        Flags indicating episode termination per step.
    truncated : jnp.ndarray, shape (n_steps, n_envs)
        Flags indicating episode truncation per step.
    next_value : jnp.ndarray, shape (n_steps, n_envs)
        Array of predicted next_values per step.
    epochs : int, optional
        Number of training epochs.

    Returns
    -------
    loss_val : jnp.ndarray
        Calculated loss.
    """
    n_steps, n_envs = reward.shape
    observation = observation.reshape(n_steps * n_envs, *observation.shape[2:])
    action = action.reshape(n_steps * n_envs, *action.shape[2:])
    value = critic_values(critic, observation).reshape(n_steps, n_envs)
    # GAE per environment (in_axes=1), then flatten for the loss
    advs, returns = jax.vmap(compute_gae, in_axes=(1, 1, 1, 1, 1), out_axes=1)(
        reward, value, next_value, terminated, truncated
    )
    advs = advs.reshape(-1)
    returns = returns.reshape(-1)
    logp = actor.log_probability(observation, action)
    loss_grad_fn = nnx.value_and_grad(ppo_loss, argnums=(0, 1))

    for _ in range(epochs):
        (loss_val), (grad_actor, grad_critic) = loss_grad_fn(
            actor, critic, logp, observation, action, advs, returns
        )
        optimizer_actor.update(actor, grad_actor)
        optimizer_critic.update(critic, grad_critic)

    return loss_val


def train_ppo(
    envs: gym.vector.VectorEnv,
    actor: StochasticPolicyBase,
    critic: nnx.Module,
    optimizer_actor: nnx.Optimizer,
    optimizer_critic: nnx.Optimizer,
    iterations: int = 3000,
    epochs: int = 1,
    batch_size: int = 64,
    seed: int = 1,
    logger: LoggerBase | None = None,
    progress_bar: bool = True,
) -> tuple[StochasticPolicyBase, nnx.Module, nnx.Optimizer, nnx.Optimizer]:
    """
    Train a PPO agent.

    Actions from a continuous action space are clipped to its bounds before
    they are passed to the environments.

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        The vectorized training environment.
    actor : StochasticPolicyBase
        The actor network.
    critic : nnx.Module
        The critic network. It maps observations to values of shape
        (n_samples, 1).
    optimizer_actor : nnx.Optimizer
        Optimizer for the actor network.
    optimizer_critic : nnx.Optimizer
        Optimizer for the critic network.
    iterations : int, optional
        Number of training iterations.
    epochs : int, optional
        Number of training epochs per iteration.
    batch_size : int, optional
        Batch size per update.
    seed : int, optional
        Random seed for reproducibility.
    logger : LoggerBase, optional
        Experiment Logger.
    progress_bar : bool, optional
        Display a progress bar during training.

    Returns
    -------
    actor : StochasticPolicyBase
        Trained actor network.
    critic : nnx.Module
        Trained critic network.
    optimizer_actor : nnx.Optimizer
        Updated actor optimizer.
    optimizer_critic : nnx.Optimizer
        Updated critic optimizer.
    """
    key = jax.random.key(seed)
    last_observation, _ = envs.reset(seed=seed)
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    assert (
        envs.metadata["autoreset_mode"] == gym.vector.AutoresetMode.SAME_STEP
    ), (
        "Vectorized Env has to be instantiated with the SAME_STEP autoreset "
        "mode."
    )

    if logger is not None:
        logger.start_new_episode()

    global_step = 0
    for iteration in trange(iterations, disable=not progress_bar):
        key, subkey = jax.random.split(key)
        (
            observation,
            action,
            reward,
            terminated,
            truncated,
            next_value,
            last_observation,
            global_step,
        ) = collect_trajectories(
            envs,
            actor,
            critic,
            subkey,
            batch_size,
            logger,
            last_observation,
            global_step,
        )

        loss_val = update_ppo(
            actor,
            critic,
            optimizer_actor,
            optimizer_critic,
            observation,
            action,
            reward,
            terminated,
            truncated,
            next_value,
            epochs,
        )

        if logger is not None:
            logger.record_stat("loss", loss_val, step=iteration)

    return actor, critic, optimizer_actor, optimizer_critic
