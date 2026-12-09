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
    Run and collect trajectories until at least `batch_size` steps are gathered.

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        The vectorized environment to interact with.
    actor : StochasticPolicyBase
        The actor network.
    critic : nnx.Module
        The critic network.
    key : jnp.ndarray
        Random key.
    batch_size : int, optional
        Minimum number of steps to collect.
    logger : LoggerBase, optional
        Experiment Logger.
    last_observation : Any, optional
        Last observation produced by the environment. Used for running
        an environment over multiple calls of this function.
    global_step : int, optional
        Global step count

    Returns
    -------
    observation : jnp.ndarray
        Array of observations.
    action : jnp.ndarray
        Actions taken per step.
    reward : jnp.ndarray
        Array of rewards per step.
    terminated : jnp.ndarray
        Flags indicating episode termination per step.
    done : jnp.ndarray
        Flags indicating the last step of an episode (termination or
        truncation) or of an environment's rollout segment. Advantages must
        not be accumulated across these steps.
    next_value : jnp.ndarray
        Array of predicted values for next steps per step. At the end of an
        episode, this is the value of its final observation.
    last_observation
        Last observation produced by the environment. Used for running
        an environment over multiple calls of this function.
    global_step : int, optional
        Global step count
    """

    observations, actions, rewards, terminated_arr, dones, next_values = [
        [] for _ in range(6)
    ]
    obs = envs.reset()[0] if last_observation is None else last_observation

    subkeys = jax.random.split(key, batch_size)
    for i in range(batch_size):
        action = actor.sample(obs, subkeys[i])
        next_obs, reward, terminated, truncated, info = envs.step(
            np.asarray(action)
        )

        observations.append(obs[jnp.newaxis])
        actions.append(action[jnp.newaxis])
        rewards.append(reward[jnp.newaxis])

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
        next_value = critic(_final_observation(next_obs, info)).flatten()
        done = np.logical_or(terminated, truncated)
        if i == batch_size - 1:  # end of each environment's segment
            done = np.ones_like(done)
        terminated_arr.append(terminated[jnp.newaxis])
        dones.append(jnp.asarray(done)[jnp.newaxis])
        next_values.append(next_value[jnp.newaxis])
        obs = next_obs

    def reshape_batch(batch):
        step_idx = 0
        env_idx = 1
        other_indices = tuple(range(2, batch.ndim))
        return jnp.permute_dims(
            batch, (env_idx, step_idx) + other_indices
        ).reshape(-1, *batch.shape[2:])

    observations = jnp.concat(observations, axis=0)
    actions = jnp.concat(actions, axis=0)
    rewards = jnp.concat(rewards, axis=0)
    terminated_arr = jnp.concat(terminated_arr, axis=0)
    dones = jnp.concat(dones, axis=0)
    next_values = jnp.concat(next_values, axis=0)

    return namedtuple(
        "PPO_Trajectory",
        [
            "observation",
            "action",
            "reward",
            "terminated",
            "done",
            "next_value",
            "last_observation",
            "global_step",
        ],
    )(
        reshape_batch(observations),
        reshape_batch(actions),
        reshape_batch(rewards).squeeze(),
        reshape_batch(terminated_arr).squeeze(),
        reshape_batch(dones).squeeze(),
        reshape_batch(next_values).squeeze(),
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
        The critic network.
    old_logps : jnp.ndarray
        Log probabilities of actions calculated during rollout.
    observations : jnp.ndarray
        Batch of observations.
    actions : jnp.ndarray
        Actions taken in each observation.
    advantages : jnp.ndarray
        Estimated advantages for each action.
    returns : jnp.ndarray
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

    values = critic(observations)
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
    next_value: jnp.ndarray,
    epochs: int = 1,
    done: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Updates the PPO agent.

    Arguments
    ---------
    actor : StochasticPolicyBase
        The actor network
    critic : nnx.Module
        The critic network
    observation : jnp.ndarray
        Array of observations.
    action : jnp.ndarray
        Actions taken per step.
    reward : jnp.ndarray
        Array of rewards per step.
    terminated : jnp.ndarray
        Flags indicating episode termination per step.
    next_value : jnp.ndarray
        Array of predicted next_values per step.
    epochs : int, optional
        Number of training epochs.
    done : jnp.ndarray, optional
        Flags indicating the last step of an episode or of an environment's
        rollout segment. Advantages are not accumulated across these steps.
        Defaults to ``terminated``.

    Returns
    -------
    loss_val : jnp.ndarray
        Calculated loss.
    """
    advs, returns = compute_gae(
        reward,
        critic(observation).flatten(),
        next_value,
        terminated,
        dones=done,
    )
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

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        The vectorized training environment.
    actor : StochasticPolicyBase
        The actor network.
    critic : nnx.Module
        The critic network.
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
    ), "Vectorized Env has to be instantiated with the SAME_STEP autoreset mode."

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
            done,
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
            next_value,
            epochs,
            done,
        )

        if logger is not None:
            logger.record_stat("loss", loss_val, step=iteration)

    return actor, critic, optimizer_actor, optimizer_critic
