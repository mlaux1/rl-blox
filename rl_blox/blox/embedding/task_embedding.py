from collections import namedtuple
from collections.abc import Callable

import gymnasium as gym
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from ..double_qnet import ContinuousClippedDoubleQNet
from ..function_approximator.layer_norm_mlp import LayerNormMLP, default_init
from ..function_approximator.mlp import MLP
from ..function_approximator.policy_head import DeterministicTanhPolicy
from ..preprocessing import make_two_hot_bins
from .model_based_encoder import DeterministicPolicyWithEncoder

default_task_embedding_init = nnx.initializers.normal(stddev=1.0)


def clip_embedding_norm(embedding: jnp.ndarray, max_norm: float) -> jnp.ndarray:
    """Scales embeddings with a norm above max_norm down to max_norm.

    Like in ``torch.nn.Embedding`` with ``max_norm``, embeddings with a larger
    norm are scaled by ``max_norm / (norm + 1e-7)``. The gradient is finite,
    also for zero embeddings and for a max_norm of 0 or infinity.

    Parameters
    ----------
    embedding : array, shape (..., n_features)
        Embeddings along the last axis.

    max_norm : float
        The maximum norm to enforce.

    Returns
    -------
    embedding : array, shape (..., n_features)
        Embeddings with a norm of at most max_norm.
    """
    return embedding * _norm_scale(embedding, max_norm)


def _norm_scale(embedding: jnp.ndarray, max_norm: float) -> jnp.ndarray:
    squared_norm = jnp.sum(jnp.square(embedding), axis=-1, keepdims=True)
    too_long = squared_norm > max_norm**2
    # Safe values within the limit keep the gradient of the branch that
    # jnp.where does not select finite, also for a max_norm of 0 or inf
    norm = jnp.sqrt(jnp.where(too_long, squared_norm, 1.0))
    limit = jnp.where(too_long, max_norm, 1.0)
    return jnp.where(too_long, limit / (norm + 1e-7), 1.0)


def limit_task_embedding_norm(max_norm: float) -> optax.GradientTransformation:
    """Limits the norm of the task embeddings after each optimizer step.

    Chain this transformation after the optimizer of a module that contains
    a :class:`TaskEmbedding`, e.g., ``optax.chain(optax.adam(1e-3),
    limit_task_embedding_norm(max_norm))``. After each step, task embeddings
    with a norm above max_norm are scaled down to max_norm like in
    :func:`clip_embedding_norm`. Other parameters are not changed. If the
    parameters contain no task embeddings, initialization raises a
    ValueError.

    Parameters
    ----------
    max_norm : float
        The maximum norm to enforce, at least 0. Pass the ``max_norm`` of the
        :class:`TaskEmbedding`. The limit applies to all task embeddings in
        the parameters.

    Returns
    -------
    transformation : optax.GradientTransformation
        Transformation of the updates that requires the parameters.
    """
    _check_max_norm(max_norm)

    def init_fn(params):
        paths = jax.tree_util.tree_flatten_with_path(params)[0]
        if not any(_is_task_embedding(path) for path, _ in paths):
            raise ValueError(
                "limit_task_embedding_norm found no task embeddings in the "
                "parameters."
            )
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError(
                "limit_task_embedding_norm requires the parameters."
            )

        def limit(path, update, param):
            if not _is_task_embedding(path):
                return update
            new_param = param + update
            scale = _norm_scale(new_param, max_norm)
            return jnp.where(scale < 1.0, new_param * scale - param, update)

        return jax.tree_util.tree_map_with_path(limit, updates, params), state

    return optax.GradientTransformation(init_fn, update_fn)


def _check_max_norm(max_norm: float):
    # Also rejects NaN, which would turn off the limit
    if not max_norm >= 0:
        raise ValueError(f"max_norm must be at least 0, but got {max_norm}.")


def _is_task_embedding(path) -> bool:
    keys = [getattr(key, "key", getattr(key, "name", None)) for key in path]
    # Parameters from nnx.split or nnx.state, unlike the pure arrays from
    # nnx.Optimizer, end in the value of the variable
    if keys[-1:] == ["value"]:
        keys = keys[:-1]
    return keys[-1:] == ["task_embeddings"]


def _task_ids(observation: jnp.ndarray, n_tasks: int) -> jnp.ndarray:
    """Reads the task IDs from the first feature of the observations.

    The task IDs are checked unless the check is traced, e.g., in a jitted
    function. Invalid task IDs get the index n_tasks.
    """
    task_id = observation[..., 0]
    rounded = jnp.round(task_id)
    valid = (task_id == rounded) & (rounded >= 0) & (rounded < n_tasks)
    # valid is traced inside jit, also for captured concrete observations
    if not isinstance(valid, jax.core.Tracer) and not jnp.all(valid):
        invalid = jnp.ravel(task_id)[~jnp.ravel(valid)][0]
        raise ValueError(
            "The first feature of each observation must be a task ID in "
            f"[0, {n_tasks}), e.g., from task_id_observation, but got "
            f"{invalid}."
        )
    # Invalid task IDs, e.g., in jit, get the out-of-range index n_tasks
    return jnp.where(valid, rounded, n_tasks).astype(jnp.int32)


class TaskEmbedding(nnx.Module):
    """Learned embeddings of the tasks.

    The first feature of each observation is the ID of its task, e.g., from
    :func:`~rl_blox.blox.multitask.task_id_observation` or a
    :class:`~rl_blox.blox.multitask.DiscreteTaskSet` with
    ``context="task_id"``. This module looks up the embedding of each
    observation's task, so a batch can mix tasks. Called on observations, it
    replaces the task ID with the embedding, e.g., as the first layer of
    :func:`create_mlp_with_task_embedding`.

    Following TD-MPC2 [1]_, the norm of the embeddings is limited to max_norm.
    To keep the learned embeddings within this limit, chain
    ``limit_task_embedding_norm(max_norm)`` after the optimizer, see
    :func:`limit_task_embedding_norm`. Embeddings above the limit are also
    scaled down when they are looked up.

    Parameters
    ----------
    n_tasks : int
        Number of tasks.

    embedding_dim : int
        Number of features of each embedding.

    rngs : nnx.Rngs
        Random number generator.

    max_norm : float, optional
        Maximum norm of each embedding, at least 0.

    References
    ----------
    .. [1] Hansen, N., Su, H., Wang, X. (2024). TD-MPC2: Scalable, Robust
       World Models for Continuous Control. In International Conference on
       Learning Representations (ICLR). https://arxiv.org/abs/2310.16828
    """

    task_embeddings: nnx.Param
    """Embeddings of the tasks, shape (n_tasks, embedding_dim)."""

    max_norm: float
    """Maximum norm of each embedding."""

    def __init__(
        self,
        n_tasks: int,
        embedding_dim: int,
        rngs: nnx.Rngs,
        max_norm: float = 1.0,
    ):
        _check_max_norm(max_norm)
        embeddings = default_task_embedding_init(
            rngs.params(), (n_tasks, embedding_dim)
        )
        self.task_embeddings = nnx.Param(
            clip_embedding_norm(embeddings, max_norm)
        )
        self.max_norm = max_norm

    def embed(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Returns the embedding of the task of each observation.

        Invalid task IDs raise a ValueError unless they are traced, e.g., in
        jit or vmap. Traced task IDs can't be checked, so invalid ones give
        NaN embeddings, e.g., fractional task IDs or task IDs outside of
        [0, n_tasks).

        Parameters
        ----------
        observation : array, shape (..., n_features)
            Observations with the task ID as first feature.

        Returns
        -------
        embedding : array, shape (..., embedding_dim)
            Task embeddings with a norm of at most max_norm.
        """
        embeddings = self.task_embeddings[...]
        # jnp.take gives NaN for n_tasks, the index of invalid task IDs
        task_id = _task_ids(observation, embeddings.shape[0])
        return clip_embedding_norm(
            jnp.take(embeddings, task_id, axis=0), self.max_norm
        )

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Replaces the task ID of each observation with its embedding.

        Parameters
        ----------
        observation : array, shape (..., n_features)
            Observations with the task ID as first feature.

        Returns
        -------
        features : array, shape (..., n_features - 1 + embedding_dim)
            Observations without the task ID, followed by the embedding.
        """
        return jnp.concatenate(
            (observation[..., 1:], self.embed(observation)), axis=-1
        )


def create_mlp_with_task_embedding(
    n_tasks: int,
    task_embedding_dim: int,
    n_features: int,
    n_outputs: int,
    hidden_nodes: list[int],
    activation: str,
    rngs: nnx.Rngs,
    max_task_embedding_norm: float = 1.0,
) -> nnx.Sequential:
    """Creates an MLP that gets a learned embedding of the task.

    The MLP gets the observations with the task ID replaced by the embedding
    of the task, see :class:`TaskEmbedding`. For example, it can be the Q
    network of DQN or DDQN for multiple tasks. Chain
    ``limit_task_embedding_norm(max_task_embedding_norm)`` after its
    optimizer, see :func:`limit_task_embedding_norm`.

    Parameters
    ----------
    n_tasks : int
        Number of tasks.

    task_embedding_dim : int
        Number of features in task embedding.

    n_features : int
        Number of features of the observations, including the task ID.

    n_outputs : int
        Number of output components.

    hidden_nodes : list
        Numbers of hidden nodes of the MLP.

    activation : str
        Activation function. Has to be the name of a function defined in the
        flax.nnx module.

    rngs : nnx.Rngs
        Random number generator.

    max_task_embedding_norm : float, optional
        Maximum norm for the task embedding.

    Returns
    -------
    mlp : nnx.Sequential
        The task embedding followed by the MLP.
    """
    return nnx.Sequential(
        TaskEmbedding(
            n_tasks, task_embedding_dim, rngs, max_task_embedding_norm
        ),
        MLP(
            n_features - 1 + task_embedding_dim,
            n_outputs,
            hidden_nodes,
            activation,
            rngs,
        ),
    )


class ModelBasedMTEncoder(nnx.Module):
    r"""Encoder for the MR.Q algorithm in multitask setting.

    The encoder learns an embedding of the tasks with a
    :class:`TaskEmbedding`, following TD-MPC2 [1]_. The first feature of each
    observation is the ID of its task. :meth:`encode_zs` replaces it with the
    embedding of the task and appends the embedding to the latent state
    representation, where :meth:`encode_zsa` and :meth:`model_head` find it.
    So a batch can mix tasks. To keep the learned embeddings within their
    norm limit, chain :func:`limit_task_embedding_norm` after the optimizer,
    as ``create_mt_mrq_state`` does.

    The multi-task MR.Q of Obando-Ceron et al. [2]_ differs: its embeddings
    are fixed CLIP embeddings of the tasks' language instructions, which are
    neither learned nor normalized, and only the observations and the
    inputs of the policy are concatenated with them.

    Parameters
    ----------
    n_tasks : int
        Number of tasks.

    task_embedding_dim : int
        Dimension of the task embedding.

    n_bins : int
        Number of bins for the two-hot encoding.

    n_state_features : int
        Number of features of the observations, including the task ID.

    n_action_features : int
        Number of action components.

    zs_dim : int
        Dimension of the latent state representation.

    za_dim : int
        Dimension of the latent action representation.

    zsa_dim : int
        Dimension of the latent state-action representation.

    hidden_nodes : list
        Numbers of hidden nodes of the MLP.

    activation : str
        Activation function. Has to be the name of a function defined in the
        flax.nnx module.

    rngs : nnx.Rngs
        Random number generator.

    max_task_embedding_norm : float
        Maximum norm for the task embedding.

    References
    ----------
    .. [1] Hansen, N., Su, H., Wang, X. (2024). TD-MPC2: Scalable, Robust
       World Models for Continuous Control. In International Conference on
       Learning Representations (ICLR). https://arxiv.org/abs/2310.16828

    .. [2] Obando-Ceron, J., Li, L., Fujimoto, S., Bacon, P.-L., Courville,
       A., Castro, P. S. (2026). Representation Learning Enables Scalable
       Multitask Deep Reinforcement Learning. arXiv:2606.05555.
       https://arxiv.org/abs/2606.05555
    """

    task_embedding: TaskEmbedding
    """Embeddings of the tasks."""

    zs: LayerNormMLP
    """Maps observations to latent state representations (nonlinear)."""

    za: nnx.Linear
    """Maps actions to latent action representations (linear)."""

    zsa: LayerNormMLP
    """Maps zs and za to latent state-action representations (nonlinear)."""

    model: nnx.Linear
    """Maps zsa to done flag, next latent state (zs), and reward (linear)."""

    zs_dim: int
    """Dimension of the latent state representation."""

    activation: Callable[[jnp.ndarray], jnp.ndarray]
    """Activation function."""

    zs_layer_norm: nnx.LayerNorm
    """Layer normalization for the latent state representation."""

    def __init__(
        self,
        n_tasks: int,
        task_embedding_dim: int,
        n_state_features: int,
        n_action_features: int,
        n_bins: int,
        zs_dim: int,
        za_dim: int,
        zsa_dim: int,
        hidden_nodes: list[int],
        activation: str,
        rngs: nnx.Rngs,
        max_task_embedding_norm: float = 1.0,
    ):
        self.task_embedding = TaskEmbedding(
            n_tasks, task_embedding_dim, rngs, max_task_embedding_norm
        )
        self.zs = LayerNormMLP(
            n_state_features - 1 + task_embedding_dim,
            zs_dim,
            hidden_nodes,
            activation,
            rngs=rngs,
        )
        self.za = nnx.Linear(
            n_action_features + task_embedding_dim,
            za_dim,
            rngs=rngs,
            kernel_init=default_init,
        )
        self.zsa = LayerNormMLP(
            zs_dim + za_dim + task_embedding_dim,
            zsa_dim,
            hidden_nodes,
            activation,
            rngs=rngs,
        )
        self.model = nnx.Linear(
            zsa_dim + task_embedding_dim,
            n_bins + zs_dim + 1,
            rngs=rngs,
            kernel_init=default_init,
        )
        self.zs_dim = zs_dim
        self.activation = getattr(nnx, activation)
        self.zs_layer_norm = nnx.LayerNorm(num_features=zs_dim, rngs=rngs)

    def encode_zsa(self, zs: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        """Encodes the state and action into latent representation.

        Parameters
        ----------
        zs : array, shape (n_samples, zs_dim + task_embedding_dim)
            Latent state representation with the task embedding.

        action : array, shape (n_samples, n_action_features)
            Action representation.

        Returns
        -------
        zsa : array, shape (n_samples, zsa_dim + task_embedding_dim)
            Latent state-action representation with the task embedding.
        """
        embedding = zs[..., self.zs_dim :]
        # Difference to original implementation! The original implementation
        # scales actions to [-1, 1]. We do not scale the actions here.
        za = self.activation(
            self.za(jnp.concatenate((action, embedding), axis=-1))
        )
        zsa = self.zsa(jnp.concatenate((zs, za), axis=-1))
        return jnp.concatenate((zsa, embedding), axis=-1)

    def encode_zs(
        self, observation: jnp.ndarray, normalize: bool = True
    ) -> jnp.ndarray:
        """Encodes the observation into a latent state representation.

        Parameters
        ----------
        observation : array, shape (n_samples, n_state_features)
            Observations with the task ID as first feature.

        normalize : bool, optional
            Apply the layer normalization and the activation function to the
            output of the state encoder.

        Returns
        -------
        zs : array, shape (n_samples, zs_dim + task_embedding_dim)
            Latent state representation with the task embedding.
        """
        embedding = self.task_embedding.embed(observation)
        zs = self.zs(
            jnp.concatenate((observation[..., 1:], embedding), axis=-1)
        )
        if normalize:
            zs = self.activation(self.zs_layer_norm(zs))
        return jnp.concatenate((zs, embedding), axis=-1)

    def model_head(
        self, zs: jnp.ndarray, action: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Predicts the full model.

        Parameters
        ----------
        zs : array, shape (n_samples, zs_dim + task_embedding_dim)
            Latent state representation with the task embedding.

        action : array, shape (n_samples, n_action_features)
            Action.

        Returns
        -------
        done : array, shape (n_samples,)
            Flag indicating whether the episode is done.
        next_zs : array, shape (n_samples, zs_dim + task_embedding_dim)
            Predicted next state representation with the task embedding.
        reward : array, shape (n_samples, n_bins)
            Two-hot encoded reward.
        """
        zsa = self.encode_zsa(zs, action)
        dzr = self.model(zsa)
        done = dzr[:, 0]
        next_zs = jnp.concatenate(
            (dzr[:, 1 : 1 + self.zs_dim], zs[:, self.zs_dim :]), axis=-1
        )
        reward = dzr[:, 1 + self.zs_dim :]
        return done, next_zs, reward


def create_model_based_mt_encoder_and_policy(
    n_tasks: int,
    task_embedding_dim: int,
    n_state_features: int,
    n_action_features: int,
    action_space: gym.spaces.Box,
    policy_hidden_nodes: list[int] | tuple[int] = (512, 512),
    policy_activation: str = "relu",
    encoder_n_bins: int = 65,
    encoder_zs_dim: int = 512,
    encoder_za_dim: int = 256,
    encoder_zsa_dim: int = 512,
    encoder_hidden_nodes: list[int] | tuple[int] = (512, 512),
    encoder_activation: str = "elu",
    rngs: nnx.Rngs | None = None,
    max_task_embedding_norm: float = 1.0,
) -> DeterministicPolicyWithEncoder:
    """Creates a model-based encoder."""
    if rngs is None:
        rngs = nnx.Rngs(0)
    encoder = ModelBasedMTEncoder(
        n_tasks=n_tasks,
        task_embedding_dim=task_embedding_dim,
        n_state_features=n_state_features,
        n_action_features=n_action_features,
        n_bins=encoder_n_bins,
        zs_dim=encoder_zs_dim,
        za_dim=encoder_za_dim,
        zsa_dim=encoder_zsa_dim,
        hidden_nodes=encoder_hidden_nodes,
        activation=encoder_activation,
        rngs=rngs,
        max_task_embedding_norm=max_task_embedding_norm,
    )
    policy_net = LayerNormMLP(
        encoder_zs_dim + task_embedding_dim,
        action_space.shape[0],
        policy_hidden_nodes,
        policy_activation,
        rngs=rngs,
    )
    policy = DeterministicTanhPolicy(policy_net, action_space)
    return DeterministicPolicyWithEncoder(encoder, policy)


def create_mt_mrq_state(
    env: gym.Env[gym.spaces.Box, gym.spaces.Box],
    n_tasks: int,
    task_embedding_dim: int = 96,
    policy_hidden_nodes: list[int] | tuple[int] = (512, 512),
    policy_activation: str = "relu",
    policy_learning_rate: float = 3e-4,
    policy_weight_decay: float = 1e-4,
    q_hidden_nodes: list[int] | tuple[int] = (512, 512, 512),
    q_activation: str = "elu",
    q_learning_rate: float = 3e-4,
    q_weight_decay: float = 1e-4,
    q_grad_clipping: float = 20.0,
    encoder_n_bins: int = 65,
    encoder_zs_dim: int = 512,
    encoder_za_dim: int = 256,
    encoder_zsa_dim: int = 512,
    encoder_hidden_nodes: list[int] | tuple[int] = (512, 512),
    encoder_activation: str = "elu",
    encoder_learning_rate: float = 1e-4,
    encoder_weight_decay: float = 1e-4,
    seed: int = 0,
    max_task_embedding_norm: float = 1.0,
):
    """Creates the state of MR.Q with task embeddings.

    The observations of env must have the task ID as first feature, see
    :class:`ModelBasedMTEncoder`, and the observation space must bound it by
    0 and n_tasks - 1 like :func:`~rl_blox.blox.multitask.task_id_observation`.
    Otherwise, a ValueError is raised. The encoder optimizer limits the norm
    of the task embeddings to max_task_embedding_norm with
    :func:`limit_task_embedding_norm`.
    """
    # Jitted training can't check the task IDs, so check the bounds here
    low = env.observation_space.low[0]
    high = env.observation_space.high[0]
    if low != 0 or high != n_tasks - 1:
        raise ValueError(
            "The first feature of the observations must be a task ID in "
            f"[0, {n_tasks}), e.g., from task_id_observation, but the "
            f"observation space bounds it by {low} and {high}."
        )
    env.action_space.seed(seed)

    rngs = nnx.Rngs(seed)
    policy_with_encoder = create_model_based_mt_encoder_and_policy(
        n_tasks=n_tasks,
        task_embedding_dim=task_embedding_dim,
        n_state_features=env.observation_space.shape[0],
        n_action_features=env.action_space.shape[0],
        action_space=env.action_space,
        max_task_embedding_norm=max_task_embedding_norm,
        policy_hidden_nodes=policy_hidden_nodes,
        policy_activation=policy_activation,
        encoder_n_bins=encoder_n_bins,
        encoder_zs_dim=encoder_zs_dim,
        encoder_za_dim=encoder_za_dim,
        encoder_zsa_dim=encoder_zsa_dim,
        encoder_hidden_nodes=encoder_hidden_nodes,
        encoder_activation=encoder_activation,
        rngs=rngs,
    )
    encoder_optimizer = nnx.Optimizer(
        policy_with_encoder.encoder,
        optax.chain(
            optax.adamw(
                learning_rate=encoder_learning_rate,
                weight_decay=encoder_weight_decay,
            ),
            limit_task_embedding_norm(
                policy_with_encoder.encoder.task_embedding.max_norm
            ),
        ),
        wrt=nnx.Param,
    )
    policy_optimizer = nnx.Optimizer(
        policy_with_encoder.policy,
        optax.adamw(
            learning_rate=policy_learning_rate,
            weight_decay=policy_weight_decay,
        ),
        wrt=nnx.Param,
    )

    q1 = LayerNormMLP(
        encoder_zsa_dim + task_embedding_dim,
        1,
        q_hidden_nodes,
        q_activation,
        rngs=rngs,
    )
    q2 = LayerNormMLP(
        encoder_zsa_dim + task_embedding_dim,
        1,
        q_hidden_nodes,
        q_activation,
        rngs=rngs,
    )
    q = ContinuousClippedDoubleQNet(q1, q2)
    q_optimizer = nnx.Optimizer(
        q,
        optax.chain(
            optax.clip_by_global_norm(q_grad_clipping),
            optax.adamw(
                learning_rate=q_learning_rate,
                weight_decay=q_weight_decay,
            ),
        ),
        wrt=nnx.Param,
    )

    the_bins = make_two_hot_bins(n_bin_edges=encoder_n_bins)

    return namedtuple(
        "MTMRQState",
        [
            "policy_with_encoder",
            "encoder_optimizer",
            "policy_optimizer",
            "q",
            "q_optimizer",
            "the_bins",
        ],
    )(
        policy_with_encoder,
        encoder_optimizer,
        policy_optimizer,
        q,
        q_optimizer,
        the_bins,
    )
