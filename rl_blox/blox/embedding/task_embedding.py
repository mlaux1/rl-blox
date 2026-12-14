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
    also for zero embeddings.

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
    # The maximum avoids the infinite gradient of the square root at 0
    norm = jnp.sqrt(jnp.maximum(squared_norm, max_norm**2))
    return jnp.where(too_long, max_norm / (norm + 1e-7), 1.0)


def embedding_renorm(embedding: nnx.Embed, max_norm: float) -> None:
    """Renormalizes the embedding to have a maximum norm of max_norm.

    This mimics the behavior of torch.nn.Embedding with max_norm.

    Parameters
    ----------
    embedding : nnx.Embed
        The embedding to renormalize.

    max_norm : float
        The maximum norm to enforce.
    """
    embedding.embedding[...] = clip_embedding_norm(
        embedding.embedding[...], max_norm
    )


def limit_task_embedding_norm(
    max_norm: float = 1.0,
) -> optax.GradientTransformation:
    """Limits the norm of the task embeddings after each optimizer step.

    Chain this transformation after the optimizer of a module with task
    embeddings, e.g., ``optax.chain(optax.adam(1e-3),
    limit_task_embedding_norm())``. After each step, task embeddings with a
    norm above max_norm are scaled down to max_norm like in
    :func:`clip_embedding_norm`. Other parameters are not changed.

    Parameters
    ----------
    max_norm : float, optional
        The maximum norm to enforce, usually the module's
        ``max_task_embedding_norm``.

    Returns
    -------
    transformation : optax.GradientTransformation
        Transformation of the updates that requires the parameters.
    """

    def init_fn(params):
        del params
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


def _is_task_embedding(path) -> bool:
    keys = [getattr(key, "key", getattr(key, "name", None)) for key in path]
    return keys[-2:] == ["_task_embedding", "embedding"]


def _task_ids(observation: jnp.ndarray, n_tasks: int) -> jnp.ndarray:
    """Reads the task IDs from the first feature of the observations.

    Concrete observations are checked. Traced observations, e.g., in a
    jitted function, can't be checked.
    """
    task_id = observation[..., 0]
    if not isinstance(task_id, jax.core.Tracer):
        valid = (
            (task_id == jnp.round(task_id))
            & (task_id >= 0)
            & (task_id < n_tasks)
        )
        if not jnp.all(valid):
            invalid = jnp.ravel(task_id)[~jnp.ravel(valid)][0]
            raise ValueError(
                "The first feature of each observation must be a task ID in "
                f"[0, {n_tasks}), e.g., from task_id_observation, but got "
                f"{invalid}."
            )
    return jnp.round(task_id).astype(jnp.int32)


def _lookup_task_embedding(
    task_embedding: nnx.Embed, observation: jnp.ndarray, max_norm: float
) -> jnp.ndarray:
    task_id = _task_ids(observation, task_embedding.num_embeddings)
    # nnx.Embed with one embedding does not support unbatched inputs
    embedding = jnp.take(task_embedding.embedding[...], task_id, 0)
    return clip_embedding_norm(embedding, max_norm)


class MTMLPQNetwork(nnx.Module):
    """Q network for multitask setting with standard MLP.

    The Q network learns an embedding of the tasks, following TD-MPC2 [1]_.
    The first feature of each observation is the ID of its task, e.g., from
    :func:`~rl_blox.blox.multitask.task_id_observation` or a
    :class:`~rl_blox.blox.multitask.DiscreteTaskSet` with
    ``context="task_id"``. The network replaces it with the embedding of the
    task, so a batch can mix tasks.

    The norm of the embeddings is limited to max_task_embedding_norm. To keep
    the learned embeddings within this limit, chain
    :func:`limit_task_embedding_norm` after the optimizer. Embeddings above
    the limit are also scaled down when they are looked up.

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

    max_task_embedding_norm : float
        Maximum norm for the task embedding.

    References
    ----------
    .. [1] Hansen, N., Su, H., Wang, X. (2024). TD-MPC2: Scalable, Robust
       World Models for Continuous Control. In International Conference on
       Learning Representations (ICLR). https://arxiv.org/abs/2310.16828
    """

    _task_embedding: nnx.Embed
    """Embedding layer for the task."""

    _q: MLP
    """Q network."""

    max_task_embedding_norm: float
    """Maximum norm for the task embedding."""

    def __init__(
        self,
        n_tasks: int,
        task_embedding_dim: int,
        n_features: int,
        n_outputs: int,
        hidden_nodes: list[int],
        activation: str,
        rngs: nnx.Rngs,
        max_task_embedding_norm: float = 1.0,
    ):
        self._task_embedding = nnx.Embed(
            num_embeddings=n_tasks,
            features=task_embedding_dim,
            rngs=rngs,
            embedding_init=default_task_embedding_init,
        )
        self.max_task_embedding_norm = max_task_embedding_norm
        embedding_renorm(self._task_embedding, max_norm=max_task_embedding_norm)
        self._q = MLP(
            n_features=n_features - 1 + task_embedding_dim,
            n_outputs=n_outputs,
            hidden_nodes=hidden_nodes,
            activation=activation,
            rngs=rngs,
        )

    def task_embedding(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Returns the embedding of the task of each observation.

        Parameters
        ----------
        observation : array, shape (..., n_features)
            Observations with the task ID as first feature.

        Returns
        -------
        embedding : array, shape (..., task_embedding_dim)
            Task embeddings with a norm of at most max_task_embedding_norm.
        """
        return _lookup_task_embedding(
            self._task_embedding, observation, self.max_task_embedding_norm
        )

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        return self._q(
            jnp.concatenate(
                (observation[..., 1:], self.task_embedding(observation)),
                axis=-1,
            )
        )


class ModelBasedMTEncoder(nnx.Module):
    r"""Encoder for the MR.Q algorithm in multitask setting.

    The encoder learns an embedding of the tasks, following TD-MPC2 [1]_.
    The first feature of each observation is the ID of its task, e.g., from
    :func:`~rl_blox.blox.multitask.task_id_observation` or a
    :class:`~rl_blox.blox.multitask.DiscreteTaskSet` with
    ``context="task_id"``. :meth:`encode_zs` replaces it with the embedding of
    the task and appends the embedding to the latent state representation,
    where :meth:`encode_zsa` and :meth:`model_head` find it. So a batch can
    mix tasks.

    The norm of the embeddings is limited to max_task_embedding_norm. To keep
    the learned embeddings within this limit, chain
    :func:`limit_task_embedding_norm` after the optimizer, as
    ``create_mt_mrq_state`` does. Embeddings above the limit are also
    scaled down when they are looked up.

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
    """

    _task_embedding: nnx.Embed
    """Embedding layer for the task."""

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

    max_task_embedding_norm: float
    """Maximum norm for the task embedding."""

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
        self._task_embedding = nnx.Embed(
            num_embeddings=n_tasks,
            features=task_embedding_dim,
            rngs=rngs,
            embedding_init=default_task_embedding_init,
        )
        self.max_task_embedding_norm = max_task_embedding_norm
        embedding_renorm(self._task_embedding, max_norm=max_task_embedding_norm)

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

    def task_embedding(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Returns the embedding of the task of each observation.

        Parameters
        ----------
        observation : array, shape (..., n_state_features)
            Observations with the task ID as first feature.

        Returns
        -------
        embedding : array, shape (..., task_embedding_dim)
            Task embeddings with a norm of at most max_task_embedding_norm.
        """
        return _lookup_task_embedding(
            self._task_embedding, observation, self.max_task_embedding_norm
        )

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

    def encode_zs(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Encodes the observation into a latent state representation.

        Parameters
        ----------
        observation : array, shape (n_samples, n_state_features)
            Observations with the task ID as first feature.

        Returns
        -------
        zs : array, shape (n_samples, zs_dim + task_embedding_dim)
            Latent state representation with the task embedding.
        """
        embedding = self.task_embedding(observation)
        zs = self.zs(
            jnp.concatenate((observation[..., 1:], embedding), axis=-1)
        )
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
):
    """Creates the state of MR.Q with task embeddings.

    The observations of env must have the task ID as first feature, see
    :class:`ModelBasedMTEncoder`. The encoder optimizer limits the norm of
    the task embeddings with :func:`limit_task_embedding_norm`.
    """
    env.action_space.seed(seed)

    rngs = nnx.Rngs(seed)
    policy_with_encoder = create_model_based_mt_encoder_and_policy(
        n_tasks=n_tasks,
        task_embedding_dim=task_embedding_dim,
        n_state_features=env.observation_space.shape[0],
        n_action_features=env.action_space.shape[0],
        action_space=env.action_space,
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
                policy_with_encoder.encoder.max_task_embedding_norm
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
