from collections import namedtuple
from functools import partial

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class ParallelReplayBuffer:
    """Replay buffer for vectorized environments, stored on a JAX device.

    Each of the ``n_envs`` environments has its own circular buffer of
    ``buffer_size`` transitions, so the total capacity is
    ``buffer_size * n_envs``. All arrays have the layout
    ``(buffer_size, n_envs, ...)``. Use :func:`parallel_buffer_add` to insert
    one vectorized step and :func:`parallel_buffer_sample` to sample
    (n-step) transitions. Both are pure functions that can be jitted.

    Create a buffer with :func:`create_parallel_replay_buffer`.
    """

    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    next_observation: jnp.ndarray
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    n_added: jnp.ndarray
    """Number of vectorized steps added so far."""

    @property
    def buffer_size(self) -> int:
        """Capacity per environment."""
        return self.reward.shape[0]

    @property
    def n_envs(self) -> int:
        """Number of environments."""
        return self.reward.shape[1]


def create_parallel_replay_buffer(
    buffer_size: int, n_envs: int, n_obs: int, n_actions: int
) -> ParallelReplayBuffer:
    """Create an empty replay buffer for vectorized environments.

    Parameters
    ----------
    buffer_size : int
        Capacity per environment.

    n_envs : int
        Number of environments.

    n_obs : int
        Number of observation components.

    n_actions : int
        Number of action components.

    Returns
    -------
    buffer : ParallelReplayBuffer
        Empty buffer.
    """
    return ParallelReplayBuffer(
        observation=jnp.zeros((buffer_size, n_envs, n_obs)),
        action=jnp.zeros((buffer_size, n_envs, n_actions)),
        reward=jnp.zeros((buffer_size, n_envs)),
        next_observation=jnp.zeros((buffer_size, n_envs, n_obs)),
        terminated=jnp.zeros((buffer_size, n_envs), dtype=bool),
        truncated=jnp.zeros((buffer_size, n_envs), dtype=bool),
        n_added=jnp.zeros((), dtype=jnp.int32),
    )


@partial(jax.jit, donate_argnums=0)
def parallel_buffer_add(
    buffer: ParallelReplayBuffer,
    observation: jnp.ndarray,
    action: jnp.ndarray,
    reward: jnp.ndarray,
    next_observation: jnp.ndarray,
    terminated: jnp.ndarray,
    truncated: jnp.ndarray,
) -> ParallelReplayBuffer:
    """Add one step of all environments.

    Parameters
    ----------
    buffer : ParallelReplayBuffer
        Replay buffer. Its memory will be reused.

    observation : array, shape (n_envs, n_obs)
        Observations.

    action : array, shape (n_envs, n_actions)
        Actions.

    reward : array, shape (n_envs,)
        Rewards.

    next_observation : array, shape (n_envs, n_obs)
        Next observations. At the end of an episode, this must be the final
        observation of the episode, not the first observation of the next one.

    terminated : array, shape (n_envs,)
        Episode reached a terminal state.

    truncated : array, shape (n_envs,)
        Episode was truncated, e.g., by a time limit.

    Returns
    -------
    buffer : ParallelReplayBuffer
        Updated replay buffer.
    """
    i = buffer.n_added % buffer.buffer_size
    return buffer.replace(
        observation=buffer.observation.at[i].set(observation),
        action=buffer.action.at[i].set(action),
        reward=buffer.reward.at[i].set(reward),
        next_observation=buffer.next_observation.at[i].set(next_observation),
        terminated=buffer.terminated.at[i].set(terminated.astype(bool)),
        truncated=buffer.truncated.at[i].set(truncated.astype(bool)),
        n_added=buffer.n_added + 1,
    )


NStepBatch = namedtuple(
    "NStepBatch",
    [
        "observation",
        "action",
        "reward",
        "next_observation",
        "bootstrap",
        "discount",
    ],
)


def parallel_buffer_sample(
    buffer: ParallelReplayBuffer,
    key: jnp.ndarray,
    batch_size_per_env: int,
    n_steps: int,
    gamma: float,
) -> NStepBatch:
    r"""Sample n-step transitions uniformly from each environment's buffer.

    For a sampled start time :math:`t`, the transition is

    .. math::

        (o_t, a_t, \sum_{k=0}^{m-1} \gamma^k r_{t+k}, o'_{t+m-1},
        1 - d_{t+m-1}, \gamma^m),

    where :math:`m \leq n` is the number of steps until (and including) the
    first step at which the episode terminated or was truncated, :math:`d`
    marks termination, and :math:`o'` is the stored next observation. A
    truncated episode is bootstrapped from its final observation.

    Only windows that do not cross the most recently written step are sampled,
    so ``n_steps - 1`` of the newest transitions are not start times yet.

    Parameters
    ----------
    buffer : ParallelReplayBuffer
        Replay buffer, must contain at least ``n_steps`` steps.

    key : array
        Key for PRNG.

    batch_size_per_env : int
        Number of samples from each environment.

    n_steps : int
        Number of steps for n-step returns.

    gamma : float
        Discount factor.

    Returns
    -------
    batch : NStepBatch
        Batch of ``n_envs * batch_size_per_env`` transitions. ``bootstrap`` is
        1.0 if the value of the next observation should be used and
        ``discount`` is :math:`\gamma^m`.
    """
    size = jnp.minimum(buffer.n_added, buffer.buffer_size)
    oldest = (buffer.n_added - size) % buffer.buffer_size
    n_starts = jnp.maximum(size - n_steps + 1, 1)
    n_envs = buffer.n_envs
    offsets = jax.random.randint(key, (n_envs, batch_size_per_env), 0, n_starts)
    start = (oldest + offsets) % buffer.buffer_size
    env_idx = jnp.broadcast_to(jnp.arange(n_envs)[:, None], start.shape)
    start = start.ravel()
    env_idx = env_idx.ravel()

    steps = (start[:, None] + jnp.arange(n_steps)[None]) % buffer.buffer_size
    envs = env_idx[:, None]
    rewards = buffer.reward[steps, envs]
    terminated = buffer.terminated[steps, envs]
    done = terminated | buffer.truncated[steps, envs]
    # alive[:, k] == 1 if no episode end before step k of the window
    alive = jnp.cumprod(
        jnp.concatenate(
            [jnp.ones_like(done[:, :1]), 1 - done[:, :-1]], axis=1
        ).astype(rewards.dtype),
        axis=1,
    )
    discounts = gamma ** jnp.arange(n_steps)
    n_step_reward = jnp.sum(alive * discounts[None] * rewards, axis=1)
    n_effective = jnp.sum(alive, axis=1).astype(jnp.int32)
    last = steps[jnp.arange(len(start)), n_effective - 1]

    return NStepBatch(
        observation=buffer.observation[start, env_idx],
        action=buffer.action[start, env_idx],
        reward=n_step_reward,
        next_observation=buffer.next_observation[last, env_idx],
        bootstrap=1.0 - buffer.terminated[last, env_idx].astype(rewards.dtype),
        discount=gamma**n_effective,
    )
