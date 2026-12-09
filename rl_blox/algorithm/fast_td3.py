import time
from collections import namedtuple
from collections.abc import Callable
from functools import partial

import chex
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from tqdm.rich import tqdm

from ..blox.distributional import categorical_projection, categorical_value
from ..blox.function_approximator.mlp import MLP
from ..blox.normalization import EmpiricalNormalization
from ..blox.parallel_replay_buffer import (
    ParallelReplayBuffer,
    create_parallel_replay_buffer,
    parallel_buffer_add,
    parallel_buffer_sample,
)
from ..logging.logger import LoggerBase


class FastTD3Actor(nnx.Module):
    """Deterministic policy of FastTD3 with observation normalization.

    The network maps normalized observations to actions in [-1, 1] through
    tanh. Calling the actor returns actions scaled to the action space.

    Parameters
    ----------
    normalizer : EmpiricalNormalization
        Normalization of observations.

    policy_net : nnx.Module
        Network that maps normalized observations to unscaled actions.

    action_space : gymnasium.spaces.Box
        Action space of a single environment.
    """

    normalizer: EmpiricalNormalization
    """Normalization of observations."""

    policy_net: nnx.Module
    """Network that maps normalized observations to unscaled actions."""

    action_scale: nnx.Variable[jnp.ndarray]
    """Scales for each component of the action."""

    action_bias: nnx.Variable[jnp.ndarray]
    """Offset for each component of the action."""

    def __init__(
        self,
        normalizer: EmpiricalNormalization,
        policy_net: nnx.Module,
        action_space: gym.spaces.Box,
    ):
        self.normalizer = normalizer
        self.policy_net = policy_net
        self.action_scale = nnx.Variable(
            jnp.asarray((action_space.high - action_space.low) / 2.0)
        )
        self.action_bias = nnx.Variable(
            jnp.asarray((action_space.high + action_space.low) / 2.0)
        )

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Action in the action space of the environment."""
        return self.to_env_action(self.normalized_action(observation))

    def normalized_action(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Action in [-1, 1]."""
        return self.mu(self.normalizer(observation))

    def mu(self, normalized_observation: jnp.ndarray) -> jnp.ndarray:
        """Action in [-1, 1] for an already normalized observation."""
        y = self.policy_net(normalized_observation)
        return jnp.tanh(y.astype(jnp.float32))

    def to_env_action(self, action: jnp.ndarray) -> jnp.ndarray:
        """Scale an action from [-1, 1] to the action space."""
        return action * self.action_scale[...] + self.action_bias[...]


class DistributionalDoubleQNet(nnx.Module):
    r"""Two categorical (C51-style) action-value distributions.

    Each network maps the concatenation of a (normalized) observation and an
    action to the logits of a categorical distribution over ``n_atoms``
    equidistant values in :math:`[v_{min}, v_{max}]`.

    Parameters
    ----------
    q1 : nnx.Module
        First network.

    q2 : nnx.Module
        Second network.

    v_min : float
        Smallest value of the support.

    v_max : float
        Largest value of the support.
    """

    def __init__(
        self, q1: nnx.Module, q2: nnx.Module, v_min: float, v_max: float
    ):
        self.q1 = q1
        self.q2 = q2
        self.v_min = v_min
        self.v_max = v_max

    def __call__(
        self, observation: jnp.ndarray, action: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Logits of both distributions."""
        x = jnp.concatenate((observation, action), axis=-1)
        return (
            self.q1(x).astype(jnp.float32),
            self.q2(x).astype(jnp.float32),
        )

    def values(
        self, observation: jnp.ndarray, action: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Expected values of both distributions."""
        logits1, logits2 = self(observation, action)
        return (
            categorical_value(jax.nn.softmax(logits1), self.v_min, self.v_max),
            categorical_value(jax.nn.softmax(logits2), self.v_min, self.v_max),
        )


def set_compute_dtype(module: nnx.Module, dtype: jnp.dtype):
    """Set the computation data type of all linear layers of a module.

    Parameters remain in their data type and are cast for the computation.

    Parameters
    ----------
    module : nnx.Module
        Module that contains ``nnx.Linear`` layers.

    dtype : dtype
        Data type of the computation, e.g., ``jnp.bfloat16``.
    """
    for _, child in nnx.iter_graph(module):
        if isinstance(child, nnx.Linear):
            child.dtype = dtype


def create_fast_td3_state(
    envs: gym.vector.VectorEnv,
    policy_hidden_nodes: list[int] | tuple[int] = (512, 256, 128),
    policy_activation: str = "relu",
    policy_learning_rate: float = 3e-4,
    policy_init_scale: float = 0.01,
    q_hidden_nodes: list[int] | tuple[int] = (1024, 512, 256),
    q_activation: str = "relu",
    q_learning_rate: float = 3e-4,
    n_atoms: int = 101,
    v_min: float = -10.0,
    v_max: float = 10.0,
    weight_decay: float = 0.1,
    compute_dtype: jnp.dtype = jnp.float32,
    seed: int = 0,
) -> namedtuple:
    """Create components for FastTD3 with the default configuration.

    The defaults are those of the original implementation for MuJoCo
    Playground. Both optimizers are AdamW.

    Parameters
    ----------
    envs : gymnasium.vector.VectorEnv
        Vectorized environment.

    policy_hidden_nodes : list of int, optional
        Hidden layers of the actor.

    policy_activation : str, optional
        Activation function of the actor.

    policy_learning_rate : float, optional
        Learning rate of the actor.

    policy_init_scale : float, optional
        Standard deviation of the initial weights of the actor's output layer.

    q_hidden_nodes : list of int, optional
        Hidden layers of each critic.

    q_activation : str, optional
        Activation function of the critic.

    q_learning_rate : float, optional
        Learning rate of the critic.

    n_atoms : int, optional
        Number of atoms of the value distribution.

    v_min : float, optional
        Smallest value of the support of the value distribution.

    v_max : float, optional
        Largest value of the support of the value distribution.

    weight_decay : float, optional
        Weight decay of AdamW for actor and critic.

    compute_dtype : dtype, optional
        Data type for the computations of all linear layers, e.g.,
        ``jnp.bfloat16`` for mixed precision. Parameters, observation
        normalization, and network outputs stay float32.

    seed : int, optional
        Seed for the initialization of the networks.

    Returns
    -------
    state : namedtuple
        ``FastTD3State(policy, policy_optimizer, q, q_optimizer)``.
    """
    n_obs = envs.single_observation_space.shape[0]
    n_act = envs.single_action_space.shape[0]
    rngs = nnx.Rngs(seed)

    policy_net = MLP(n_obs, n_act, policy_hidden_nodes, policy_activation, rngs)
    policy_net.output_layer.kernel[...] = policy_init_scale * (
        jax.random.normal(rngs.params(), policy_net.output_layer.kernel.shape)
    )
    policy_net.output_layer.bias[...] = jnp.zeros_like(
        policy_net.output_layer.bias[...]
    )
    policy = FastTD3Actor(
        EmpiricalNormalization(n_obs), policy_net, envs.single_action_space
    )
    policy_optimizer = nnx.Optimizer(
        policy,
        optax.adamw(policy_learning_rate, weight_decay=weight_decay),
        wrt=nnx.Param,
    )

    q = DistributionalDoubleQNet(
        MLP(n_obs + n_act, n_atoms, q_hidden_nodes, q_activation, rngs),
        MLP(n_obs + n_act, n_atoms, q_hidden_nodes, q_activation, rngs),
        v_min,
        v_max,
    )
    set_compute_dtype(policy, compute_dtype)
    set_compute_dtype(q, compute_dtype)
    q_optimizer = nnx.Optimizer(
        q,
        optax.adamw(q_learning_rate, weight_decay=weight_decay),
        wrt=nnx.Param,
    )

    return namedtuple(
        "FastTD3State", ["policy", "policy_optimizer", "q", "q_optimizer"]
    )(policy, policy_optimizer, q, q_optimizer)


def fast_td3_critic_loss(
    q: DistributionalDoubleQNet,
    observation: jnp.ndarray,
    action: jnp.ndarray,
    target_probs1: jnp.ndarray,
    target_probs2: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Cross-entropy loss of both critics with their projected targets.

    .. math::

        \mathcal{L}(\theta) = -\frac{1}{N} \sum_{n=1}^N \sum_{k=1}^2
        \sum_i (\Phi \hat{p})_{k,n,i} \log p^{\theta_k}_i(o_n, a_n)

    Parameters
    ----------
    q : DistributionalDoubleQNet
        Critic.

    observation : array, shape (n_samples, n_obs)
        Normalized observations.

    action : array, shape (n_samples, n_actions)
        Actions in [-1, 1].

    target_probs1 : array, shape (n_samples, n_atoms)
        Projected target distribution for the first critic.

    target_probs2 : array, shape (n_samples, n_atoms)
        Projected target distribution for the second critic.

    Returns
    -------
    loss : float
        Loss.

    q_mean : float
        Mean expected value of the first critic.
    """
    logits1, logits2 = q(observation, action)
    log_p1 = jax.nn.log_softmax(logits1)
    log_p2 = jax.nn.log_softmax(logits2)
    loss = -jnp.mean(jnp.sum(target_probs1 * log_p1, axis=-1)) - jnp.mean(
        jnp.sum(target_probs2 * log_p2, axis=-1)
    )
    q_mean = jnp.mean(categorical_value(jnp.exp(log_p1), q.v_min, q.v_max))
    return loss, q_mean


def fast_td3_actor_loss(
    policy: FastTD3Actor,
    q: DistributionalDoubleQNet,
    observation: jnp.ndarray,
    use_cdq: bool = True,
) -> jnp.ndarray:
    r"""Deterministic policy gradient loss with distributional critics.

    .. math::

        \mathcal{L}(\theta) = -\frac{1}{N} \sum_{n=1}^N
        f(Q_1(o_n, \pi_{\theta}(o_n)), Q_2(o_n, \pi_{\theta}(o_n)))

    where :math:`Q_k` is the expected value of the k-th distribution and
    :math:`f` is the minimum if ``use_cdq`` else the mean.

    Parameters
    ----------
    policy : FastTD3Actor
        Actor.

    q : DistributionalDoubleQNet
        Critic.

    observation : array, shape (n_samples, n_obs)
        Normalized observations.

    use_cdq : bool, optional
        Use the minimum of both critics instead of the mean.

    Returns
    -------
    loss : float
        Loss.
    """
    q1, q2 = q.values(observation, policy.mu(observation))
    q_value = jnp.minimum(q1, q2) if use_cdq else 0.5 * (q1 + q2)
    return -jnp.mean(q_value)


@partial(
    nnx.jit,
    static_argnames=(
        "batch_size_per_env",
        "n_steps",
        "gamma",
        "policy_noise",
        "noise_clip",
        "tau",
        "use_cdq",
        "num_updates",
        "policy_delay",
        "phase",
    ),
)
def fast_td3_update(
    policy: FastTD3Actor,
    policy_optimizer: nnx.Optimizer,
    q: DistributionalDoubleQNet,
    q_target: DistributionalDoubleQNet,
    q_optimizer: nnx.Optimizer,
    buffer: ParallelReplayBuffer,
    key: jnp.ndarray,
    batch_size_per_env: int,
    n_steps: int,
    gamma: float,
    policy_noise: float,
    noise_clip: float,
    tau: float,
    use_cdq: bool,
    num_updates: int,
    policy_delay: int,
    phase: int,
) -> dict[str, jnp.ndarray]:
    """Gradient updates of FastTD3 after one vectorized environment step.

    Each of the ``num_updates`` updates samples a new batch, updates the
    critic, the target critic (Polyak averaging), and, on every
    ``policy_delay``-th update, the actor.

    Parameters
    ----------
    policy : FastTD3Actor
        Actor.

    policy_optimizer : nnx.Optimizer
        Optimizer of the actor.

    q : DistributionalDoubleQNet
        Critic.

    q_target : DistributionalDoubleQNet
        Target critic.

    q_optimizer : nnx.Optimizer
        Optimizer of the critic.

    buffer : ParallelReplayBuffer
        Replay buffer.

    key : array
        Key for PRNG.

    batch_size_per_env : int
        Samples per environment in one batch.

    n_steps : int
        Number of steps of n-step returns.

    gamma : float
        Discount factor.

    policy_noise : float
        Standard deviation of target policy smoothing noise.

    noise_clip : float
        Limit of target policy smoothing noise.

    tau : float
        Coefficient of Polyak averaging for the target critic.

    use_cdq : bool
        Clipped double Q-learning: use the target distribution with the
        smaller expected value for both critics and the smaller value in the
        actor loss.

    num_updates : int
        Number of updates.

    policy_delay : int
        The actor is updated every ``policy_delay`` updates.

    phase : int
        Number of updates before this call modulo ``policy_delay``.

    Returns
    -------
    stats : dict
        Losses and mean Q value of the last update.
    """
    stats = {}
    for i in range(num_updates):
        key, sample_key, noise_key = jax.random.split(key, 3)
        batch = parallel_buffer_sample(
            buffer, sample_key, batch_size_per_env, n_steps, gamma
        )
        observation = policy.normalizer(batch.observation)
        next_observation = policy.normalizer(batch.next_observation)

        # target policy smoothing with the current actor
        next_action = policy.mu(next_observation)
        noise = jnp.clip(
            policy_noise * jax.random.normal(noise_key, next_action.shape),
            -noise_clip,
            noise_clip,
        )
        next_action = jnp.clip(next_action + noise, -1.0, 1.0)

        logits1, logits2 = q_target(next_observation, next_action)
        probs1 = jax.nn.softmax(logits1)
        probs2 = jax.nn.softmax(logits2)
        project = partial(
            categorical_projection,
            rewards=batch.reward,
            bootstrap=batch.bootstrap,
            discount=batch.discount,
            v_min=q.v_min,
            v_max=q.v_max,
        )
        target1 = project(probs1)
        target2 = project(probs2)
        if use_cdq:
            v1 = categorical_value(probs1, q.v_min, q.v_max)
            v2 = categorical_value(probs2, q.v_min, q.v_max)
            target1 = jnp.where((v1 < v2)[:, None], target1, target2)
            target2 = target1
        target1 = jax.lax.stop_gradient(target1)
        target2 = jax.lax.stop_gradient(target2)

        (q_loss, q_mean), grads = nnx.value_and_grad(
            fast_td3_critic_loss, has_aux=True
        )(q, observation, batch.action, target1, target2)
        q_optimizer.update(q, grads)
        stats["q loss"] = q_loss
        stats["q mean"] = q_mean

        if (phase + i) % policy_delay == policy_delay - 1:
            policy_loss, grads = nnx.value_and_grad(fast_td3_actor_loss)(
                policy, q, observation, use_cdq
            )
            policy_optimizer.update(policy, grads)
            stats["policy loss"] = policy_loss

        params = nnx.state(q, nnx.Param)
        target_params = nnx.state(q_target, nnx.Param)
        nnx.update(
            q_target, optax.incremental_update(params, target_params, tau)
        )
    return stats


@nnx.jit
def fast_td3_explore(
    policy: FastTD3Actor,
    observation: jnp.ndarray,
    noise_scales: jnp.ndarray,
    resample: jnp.ndarray,
    key: jnp.ndarray,
    std_min: float,
    std_max: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Exploration with Gaussian noise of a different scale per environment.

    The noise scale of each environment is drawn from
    :math:`\mathcal{U}(\sigma_{min}, \sigma_{max})` at the start of each of
    its episodes, so that the parallel environments explore with mixed noise
    levels.

    Parameters
    ----------
    policy : FastTD3Actor
        Actor.

    observation : array, shape (n_envs, n_obs)
        Observations.

    noise_scales : array, shape (n_envs, 1)
        Current noise scales.

    resample : array, shape (n_envs,)
        Environments for which a new episode started.

    key : array
        Key for PRNG.

    std_min : float
        Minimum noise scale.

    std_max : float
        Maximum noise scale.

    Returns
    -------
    action : array, shape (n_envs, n_actions)
        Actions in [-1, 1].

    noise_scales : array, shape (n_envs, 1)
        Updated noise scales.
    """
    scale_key, noise_key = jax.random.split(key)
    new_scales = jax.random.uniform(
        scale_key, noise_scales.shape, minval=std_min, maxval=std_max
    )
    noise_scales = jnp.where(resample[:, None], new_scales, noise_scales)
    action = policy.normalized_action(observation)
    action = action + noise_scales * jax.random.normal(noise_key, action.shape)
    return jnp.clip(action, -1.0, 1.0), noise_scales


@nnx.jit
def _update_normalizer(policy: FastTD3Actor, observation: jnp.ndarray):
    policy.normalizer.update(observation)


def _zero_episode_stats():
    return (
        jnp.zeros(()),
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.int32),
    )


@jax.jit
def _episode_stats(running, stats, reward, done):
    ret, length = running
    ret = ret + reward
    length = length + 1
    sum_ret, sum_len, count = stats
    stats = (
        sum_ret + jnp.sum(jnp.where(done, ret, 0.0)),
        sum_len + jnp.sum(jnp.where(done, length, 0)),
        count + jnp.sum(done),
    )
    running = (jnp.where(done, 0.0, ret), jnp.where(done, 0, length))
    return running, stats


def _final_observation(next_obs, info):
    """Replace the observation after an autoreset by the final observation."""
    if "final_obs" not in info:
        return next_obs
    mask = info["_final_obs"]
    final_obs = info["final_obs"]
    if isinstance(final_obs, np.ndarray) and final_obs.dtype == object:
        true_next_obs = np.array(next_obs, dtype=np.float32, copy=True)
        for i in np.flatnonzero(mask):
            true_next_obs[i] = final_obs[i]
        return jnp.asarray(true_next_obs)
    return jnp.where(jnp.asarray(mask)[:, None], final_obs, next_obs)


def train_fast_td3(
    envs: gym.vector.VectorEnv,
    policy: FastTD3Actor,
    policy_optimizer: nnx.Optimizer,
    q: DistributionalDoubleQNet,
    q_optimizer: nnx.Optimizer,
    seed: int = 1,
    total_timesteps: int = 100_000_000,
    buffer_size: int = 10_240,
    gamma: float = 0.99,
    tau: float = 0.1,
    n_steps: int = 1,
    batch_size: int = 32_768,
    num_updates: int = 2,
    policy_delay: int = 2,
    policy_noise: float = 0.001,
    noise_clip: float = 0.5,
    std_min: float = 0.001,
    std_max: float = 0.4,
    use_cdq: bool = True,
    learning_starts: int = 10,
    replay_buffer: ParallelReplayBuffer | None = None,
    q_target: DistributionalDoubleQNet | None = None,
    logger: LoggerBase | None = None,
    log_interval: int = 100,
    callback: Callable[[int, FastTD3Actor], None] | None = None,
    callback_interval: int = 1000,
    progress_bar: bool = True,
) -> namedtuple:
    r"""FastTD3.

    FastTD3 [1]_ is TD3 tuned for massively parallel simulation. It collects
    one transition from each of many parallel environments per step and
    makes a few gradient updates with very large batches. Compared to TD3:

    1. Parallel environments, each with its own replay buffer of
       ``buffer_size`` transitions, and large batches sampled uniformly over
       environments.
    2. Distributional critic (C51-style categorical distribution over
       ``n_atoms`` values in :math:`[v_{min}, v_{max}]`), trained with
       cross-entropy to the projected distributional Bellman target
       (:func:`~.blox.distributional.categorical_projection`). With clipped
       double Q-learning, the target distribution with the smaller expected
       value is used for both critics.
    3. Exploration noise with a scale per environment drawn from
       :math:`\mathcal{U}(\sigma_{min}, \sigma_{max})` at the start of
       each episode (:func:`fast_td3_explore`).
    4. No target actor: target policy smoothing uses the current actor.
    5. Optional n-step returns, observation normalization, AdamW with weight
       decay, and a fast target critic (:math:`\tau = 0.1`).

    Parameters
    ----------
    envs : gymnasium.vector.VectorEnv
        Vectorized environment with ``SAME_STEP`` autoreset mode, e.g.,
        :class:`~rl_blox.util.playground.PlaygroundVectorEnv` or one created
        with ``gymnasium.make_vec``. If ``envs.metadata["jax"]`` is True,
        actions are passed as JAX arrays, otherwise as NumPy arrays.

    policy : FastTD3Actor
        Actor.

    policy_optimizer : nnx.Optimizer
        Optimizer of the actor.

    q : DistributionalDoubleQNet
        Critic.

    q_optimizer : nnx.Optimizer
        Optimizer of the critic.

    seed : int, optional
        Seed for the environment and for sampling.

    total_timesteps : int, optional
        Number of transitions to collect, summed over all environments.

    buffer_size : int, optional
        Capacity of the replay buffer per environment.

    gamma : float, optional
        Discount factor.

    tau : float, optional
        Coefficient of Polyak averaging for the target critic.

    n_steps : int, optional
        Number of steps for n-step returns.

    batch_size : int, optional
        Number of transitions per gradient update. Each environment
        contributes ``max(1, batch_size // n_envs)``.

    num_updates : int, optional
        Number of critic updates per vectorized environment step.

    policy_delay : int, optional
        The actor is updated after every ``policy_delay``-th critic update.

    policy_noise : float, optional
        Standard deviation of the target policy smoothing noise (actions are
        in [-1, 1]).

    noise_clip : float, optional
        Limit of the target policy smoothing noise.

    std_min : float, optional
        Minimum standard deviation of exploration noise.

    std_max : float, optional
        Maximum standard deviation of exploration noise.

    use_cdq : bool, optional
        Clipped double Q-learning. Otherwise, each critic uses its own target
        and the actor maximizes the mean of both.

    learning_starts : int, optional
        Number of vectorized environment steps before updates start. At least
        ``n_steps``.

    replay_buffer : ParallelReplayBuffer, optional
        Replay buffer to continue training.

    q_target : DistributionalDoubleQNet, optional
        Target critic to continue training.

    logger : LoggerBase, optional
        Experiment logger.

    log_interval : int, optional
        Log statistics every ``log_interval`` vectorized steps.

    callback : callable, optional
        Called as ``callback(global_step, policy)`` every
        ``callback_interval`` vectorized steps and after training, e.g., for
        evaluation.

    callback_interval : int, optional
        Interval for ``callback`` in vectorized steps.

    progress_bar : bool, optional
        Show a progress bar.

    Returns
    -------
    result : namedtuple
        ``FastTD3Result(policy, policy_optimizer, q, q_target, q_optimizer,
        replay_buffer, global_step)``. ``global_step`` is the number of
        collected transitions.

    Notes
    -----

    Logging (every ``log_interval`` vectorized steps)

    * ``return`` - mean return of training episodes that ended since the last
      log
    * ``episode length`` - their mean length
    * ``q loss`` - loss of the critic
    * ``q mean`` - mean expected value of the first critic for the batch
    * ``policy loss`` - loss of the actor
    * ``transitions per second`` - throughput of training

    Differences to the original implementation: actions are clipped to
    [-1, 1] after adding exploration noise, the observation normalizer is
    updated only with collected observations (not with replayed batches),
    and n-step windows end at the first termination or truncation.

    References
    ----------
    .. [1] Seo, Y., Sferrazza, C., Geng, H., Nauman, M., Yin, Z.-H.,
       Abbeel, P. (2025). FastTD3: Simple, Fast, and Capable Reinforcement
       Learning for Humanoid Control. arXiv:2505.22642.
       https://arxiv.org/abs/2505.22642

    See Also
    --------
    .td3.train_td3
        TD3 with a single environment.
    """
    assert isinstance(envs.single_action_space, gym.spaces.Box)
    assert (
        envs.metadata.get("autoreset_mode")
        == gym.vector.AutoresetMode.SAME_STEP
    ), "Vectorized env must use the SAME_STEP autoreset mode."
    chex.assert_scalar_in(tau, 0.0, 1.0)
    learning_starts = max(learning_starts, n_steps)

    n_envs = envs.num_envs
    n_obs = envs.single_observation_space.shape[0]
    n_act = envs.single_action_space.shape[0]
    batch_size_per_env = max(1, batch_size // n_envs)
    jax_actions = envs.metadata.get("jax", False)
    n_iterations = total_timesteps // n_envs

    if replay_buffer is None:
        replay_buffer = create_parallel_replay_buffer(
            buffer_size, n_envs, n_obs, n_act
        )
    if q_target is None:
        q_target = nnx.clone(q)

    key = jax.random.key(seed)
    key, scale_key = jax.random.split(key)
    noise_scales = jax.random.uniform(
        scale_key, (n_envs, 1), minval=std_min, maxval=std_max
    )
    done = jnp.zeros(n_envs, dtype=bool)
    running = (jnp.zeros(n_envs), jnp.zeros(n_envs, dtype=jnp.int32))
    episode_stats = _zero_episode_stats()

    obs, _ = envs.reset(seed=seed)
    obs = jnp.asarray(obs, dtype=jnp.float32)
    _update_normalizer(policy, obs)

    n_updates = 0
    stats = {}
    start_time = time.time()
    last_log_time, last_log_iteration = start_time, 0
    for iteration in tqdm(range(n_iterations), disable=not progress_bar):
        key, explore_key, update_key = jax.random.split(key, 3)
        action, noise_scales = fast_td3_explore(
            policy, obs, noise_scales, done, explore_key, std_min, std_max
        )
        env_action = policy.to_env_action(action)
        if not jax_actions:
            env_action = np.asarray(env_action)
        next_obs, reward, terminated, truncated, info = envs.step(env_action)

        next_obs = jnp.asarray(next_obs, dtype=jnp.float32)
        reward = jnp.asarray(reward, dtype=jnp.float32)
        terminated = jnp.asarray(terminated)
        truncated = jnp.asarray(truncated)
        done = terminated | truncated
        replay_buffer = parallel_buffer_add(
            replay_buffer,
            obs,
            action,
            reward,
            _final_observation(next_obs, info),
            terminated,
            truncated,
        )
        running, episode_stats = _episode_stats(
            running, episode_stats, reward, done
        )
        obs = next_obs
        _update_normalizer(policy, obs)

        if iteration + 1 >= learning_starts:
            stats = fast_td3_update(
                policy,
                policy_optimizer,
                q,
                q_target,
                q_optimizer,
                replay_buffer,
                update_key,
                batch_size_per_env=batch_size_per_env,
                n_steps=n_steps,
                gamma=gamma,
                policy_noise=policy_noise,
                noise_clip=noise_clip,
                tau=tau,
                use_cdq=use_cdq,
                num_updates=num_updates,
                policy_delay=policy_delay,
                phase=n_updates % policy_delay,
            )
            n_updates += num_updates

        global_step = (iteration + 1) * n_envs
        if logger is not None and (iteration + 1) % log_interval == 0:
            sum_ret, sum_len, count = jax.device_get(episode_stats)
            if count > 0:
                logger.record_stat(
                    "return", float(sum_ret / count), step=global_step
                )
                logger.record_stat(
                    "episode length", float(sum_len / count), step=global_step
                )
            episode_stats = _zero_episode_stats()
            for k, v in stats.items():
                logger.record_stat(k, float(v), step=global_step)
            now = time.time()
            logger.record_stat(
                "transitions per second",
                (iteration + 1 - last_log_iteration)
                * n_envs
                / (now - last_log_time),
                step=global_step,
            )
            last_log_time, last_log_iteration = now, iteration + 1
        if callback is not None and (iteration + 1) % callback_interval == 0:
            callback(global_step, policy)

    global_step = n_iterations * n_envs
    if callback is not None and n_iterations % callback_interval != 0:
        callback(global_step, policy)

    return namedtuple(
        "FastTD3Result",
        [
            "policy",
            "policy_optimizer",
            "q",
            "q_target",
            "q_optimizer",
            "replay_buffer",
            "global_step",
        ],
    )(
        policy,
        policy_optimizer,
        q,
        q_target,
        q_optimizer,
        replay_buffer,
        global_step,
    )
