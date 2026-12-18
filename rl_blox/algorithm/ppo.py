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
from ..blox.rollout import (
    next_observation_before_reset,
    require_same_step_autoreset,
)
from ..blox.state_value import critic_values
from ..logging.logger import LoggerBase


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
        next_value = critic_values(
            critic, next_observation_before_reset(next_obs, info)
        )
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
    value_weight: float = 0.5,
    entropy_weight: float = 0.0,
) -> jnp.ndarray:
    """
    Calculate the PPO loss.

    The loss is the negative clipped surrogate objective plus
    ``value_weight`` times the mean squared error of the values minus
    ``entropy_weight`` times the mean entropy of the policy.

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
        Clipping range of the probability ratio.
    value_weight : float, optional
        Weight of the value loss.
    entropy_weight : float, optional
        Weight of the entropy bonus. The entropy is only computed if the
        weight is not 0, so that policies without a closed-form entropy can
        be used. Under jit, it has to be a static argument.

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

    loss = policy_loss + value_weight * value_loss
    if entropy_weight != 0.0:
        loss -= entropy_weight * actor.entropy(observations).mean()
    return loss


def _check_minibatches(
    n_samples: int, n_minibatches: int, normalize_advantages: bool
):
    """Raise a ValueError if the samples can't be split into minibatches."""
    if n_minibatches < 1 or n_samples % n_minibatches != 0:
        raise ValueError(
            f"n_minibatches={n_minibatches} has to be a positive divisor of "
            f"the number of samples {n_samples}."
        )
    if normalize_advantages and n_samples // n_minibatches < 2:
        raise ValueError(
            "Normalizing the advantages of a minibatch needs at least 2 "
            f"samples, but n_minibatches={n_minibatches} splits {n_samples} "
            "samples into minibatches of 1."
        )


def _minibatch_indices(
    key: jnp.ndarray, n_samples: int, epochs: int, n_minibatches: int
) -> jnp.ndarray:
    """Shuffled sample indices with one row per minibatch.

    Each epoch is a new permutation of all samples. The rows of the epochs
    follow each other.
    """
    permutations = jax.vmap(lambda k: jax.random.permutation(k, n_samples))(
        jax.random.split(key, epochs)
    )
    return permutations.reshape(
        epochs * n_minibatches, n_samples // n_minibatches
    )


@partial(
    nnx.jit,
    static_argnames=(
        "epochs",
        "n_minibatches",
        "entropy_weight",
        "normalize_advantages",
    ),
)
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
    key: jnp.ndarray,
    epochs: int = 1,
    n_minibatches: int = 1,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip: float = 0.2,
    value_weight: float = 0.5,
    entropy_weight: float = 0.0,
    normalize_advantages: bool = True,
) -> jnp.ndarray:
    """Updates the PPO agent.

    The advantages are computed per environment. All arrays have the layout
    (n_steps, n_envs, ...) of :func:`collect_trajectories`. Each epoch
    shuffles the samples of all environments and splits them into
    ``n_minibatches`` minibatches of equal size. Actor and critic are updated
    once per minibatch.

    Arguments
    ---------
    actor : StochasticPolicyBase
        The actor network
    critic : nnx.Module
        The critic network. It maps observations to values of shape
        (n_samples, 1).
    optimizer_actor : nnx.Optimizer
        Optimizer for the actor network.
    optimizer_critic : nnx.Optimizer
        Optimizer for the critic network.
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
    key : jnp.ndarray
        Random key for shuffling the samples.
    epochs : int, optional
        Number of passes over the samples.
    n_minibatches : int, optional
        Number of minibatches per epoch. It has to divide n_steps * n_envs.
        With ``normalize_advantages``, each minibatch needs at least 2
        samples.
    gamma : float, optional
        Discount factor.
    gae_lambda : float, optional
        Lambda of the generalized advantage estimation.
    clip : float, optional
        Clipping range of the probability ratio.
    value_weight : float, optional
        Weight of the value loss.
    entropy_weight : float, optional
        Weight of the entropy bonus.
    normalize_advantages : bool, optional
        Normalize the advantages of each minibatch to mean 0 and standard
        deviation 1.

    Returns
    -------
    loss_val : jnp.ndarray
        Loss of the last minibatch before its update.

    Raises
    ------
    ValueError
        If ``n_minibatches`` isn't a positive divisor of n_steps * n_envs,
        or if a minibatch would have fewer than 2 samples with
        ``normalize_advantages``.
    """
    n_steps, n_envs = reward.shape
    _check_minibatches(n_steps * n_envs, n_minibatches, normalize_advantages)
    observation = observation.reshape(n_steps * n_envs, *observation.shape[2:])
    action = action.reshape(n_steps * n_envs, *action.shape[2:])
    value = critic_values(critic, observation).reshape(n_steps, n_envs)
    # GAE per environment (in_axes=1), then flatten for the loss
    advantages, returns = jax.vmap(
        partial(compute_gae, gamma=gamma, lmbda=gae_lambda),
        in_axes=(1, 1, 1, 1, 1),
        out_axes=1,
    )(reward, value, next_value, terminated, truncated)
    samples = (
        actor.log_probability(observation, action),
        observation,
        action,
        advantages.reshape(-1),
        returns.reshape(-1),
    )
    minibatches = _minibatch_indices(
        key, n_steps * n_envs, epochs, n_minibatches
    )

    @nnx.scan(in_axes=(nnx.Carry, None, 0), out_axes=(nnx.Carry, 0))
    def minibatch_update(models, samples, indices):
        actor, critic, optimizer_actor, optimizer_critic = models
        old_logps, observation, action, advantages, returns = (
            x[indices] for x in samples
        )
        if normalize_advantages:
            advantages = (advantages - advantages.mean()) / (
                advantages.std() + 1e-8
            )
        loss, (grad_actor, grad_critic) = nnx.value_and_grad(
            ppo_loss, argnums=(0, 1)
        )(
            actor,
            critic,
            old_logps,
            observation,
            action,
            advantages,
            returns,
            clip,
            value_weight,
            entropy_weight,
        )
        optimizer_actor.update(actor, grad_actor)
        optimizer_critic.update(critic, grad_critic)
        return (actor, critic, optimizer_actor, optimizer_critic), loss

    _, losses = minibatch_update(
        (actor, critic, optimizer_actor, optimizer_critic),
        samples,
        minibatches,
    )
    return losses[-1]


def train_ppo(
    envs: gym.vector.VectorEnv,
    actor: StochasticPolicyBase,
    critic: nnx.Module,
    optimizer_actor: nnx.Optimizer,
    optimizer_critic: nnx.Optimizer,
    iterations: int = 3000,
    epochs: int = 1,
    batch_size: int = 64,
    n_minibatches: int = 1,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip: float = 0.2,
    value_weight: float = 0.5,
    entropy_weight: float = 0.0,
    normalize_advantages: bool = True,
    seed: int = 1,
    logger: LoggerBase | None = None,
    progress_bar: bool = True,
) -> tuple[StochasticPolicyBase, nnx.Module, nnx.Optimizer, nnx.Optimizer]:
    """
    Train a PPO agent.

    Actions from a continuous action space are clipped to its bounds before
    they are passed to the environments. The gradients can be clipped with
    the optimizers, e.g., with ``optax.clip_by_global_norm``.

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        The vectorized training environment. It has to use the SAME_STEP
        autoreset mode.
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
        Number of passes over the samples of an iteration.
    batch_size : int, optional
        Number of steps per environment and iteration. The steps of all
        environments are the samples of an iteration.
    n_minibatches : int, optional
        Number of minibatches per epoch. It has to divide
        batch_size * n_envs. With ``normalize_advantages``, each minibatch
        needs at least 2 samples.
    gamma : float, optional
        Discount factor.
    gae_lambda : float, optional
        Lambda of the generalized advantage estimation.
    clip : float, optional
        Clipping range of the probability ratio.
    value_weight : float, optional
        Weight of the value loss.
    entropy_weight : float, optional
        Weight of the entropy bonus. The entropy is only computed if the
        weight is not 0.
    normalize_advantages : bool, optional
        Normalize the advantages of each minibatch to mean 0 and standard
        deviation 1.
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

    Raises
    ------
    ValueError
        If the vectorized environment doesn't use the SAME_STEP autoreset
        mode, if ``n_minibatches`` isn't a positive divisor of
        batch_size * n_envs, or if a minibatch would have fewer than 2
        samples with ``normalize_advantages``.
    NotImplementedError
        If ``entropy_weight`` is not 0 and the actor has no closed-form
        entropy, e.g.,
        :class:`~.blox.function_approximator.policy_head.GaussianTanhPolicy`.
    """
    require_same_step_autoreset(envs)
    _check_minibatches(
        batch_size * envs.num_envs, n_minibatches, normalize_advantages
    )
    key = jax.random.key(seed)
    last_observation, _ = envs.reset(seed=seed)
    if entropy_weight != 0.0:
        # fails before the first rollout if the actor has no entropy
        actor.entropy(jnp.asarray(last_observation))
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)

    if logger is not None:
        logger.start_new_episode()

    global_step = 0
    for iteration in trange(iterations, disable=not progress_bar):
        key, subkey, update_key = jax.random.split(key, 3)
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
            update_key,
            epochs,
            n_minibatches,
            gamma,
            gae_lambda,
            clip,
            value_weight,
            entropy_weight,
            normalize_advantages,
        )

        if logger is not None:
            logger.record_stat("loss", loss_val, step=iteration)

    return actor, critic, optimizer_actor, optimizer_critic
