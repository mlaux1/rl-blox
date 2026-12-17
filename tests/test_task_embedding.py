from collections import namedtuple
from functools import partial

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from numpy.testing import assert_allclose, assert_array_equal

from rl_blox.algorithm.ddqn import train_ddqn
from rl_blox.algorithm.mrq import RewardScales, train_mrq
from rl_blox.algorithm.uniform_task_sampling import train_uts
from rl_blox.blox.embedding.model_based_encoder import model_based_encoder_loss
from rl_blox.blox.embedding.task_embedding import (
    ModelBasedMTEncoder,
    TaskEmbedding,
    clip_embedding_norm,
    create_mlp_with_task_embedding,
    create_mt_mrq_state,
    limit_task_embedding_norm,
)
from rl_blox.blox.multitask import DiscreteTaskSet
from rl_blox.blox.preprocessing import make_two_hot_bins
from rl_blox.blox.replay_buffer import (
    MultiTaskReplayBuffer,
    ReplayBuffer,
    SubtrajectoryReplayBufferPER,
)
from rl_blox.blox.target_net import hard_target_net_update

N_TASKS = 3


def make_q_net(seed=0):
    return create_mlp_with_task_embedding(
        n_tasks=N_TASKS,
        task_embedding_dim=4,
        n_features=3,
        n_outputs=2,
        hidden_nodes=[8],
        activation="relu",
        rngs=nnx.Rngs(seed),
    )


def make_observations(task_ids, seed=0):
    features = np.random.default_rng(seed).normal(size=(len(task_ids), 2))
    return jnp.asarray(np.column_stack((task_ids, features)), jnp.float32)


def embedding_norms(task_embedding):
    return jnp.linalg.norm(task_embedding.task_embeddings[...], axis=-1)


@nnx.jit
def sgd_step(optimizer, q_net, observations):
    def loss(q_net):
        return -jnp.sum(q_net(observations))

    optimizer.update(q_net, nnx.grad(loss)(q_net))


def test_task_embedding_replaces_task_id():
    task_embedding = TaskEmbedding(N_TASKS, 4, nnx.Rngs(0))
    observations = make_observations([0, 2, 1, 0])

    features = task_embedding(observations)

    table = clip_embedding_norm(task_embedding.task_embeddings[...], 1.0)
    assert_array_equal(features[:, :2], observations[:, 1:])
    assert_array_equal(features[:, 2:], table[np.array([0, 2, 1, 0])])
    assert_array_equal(task_embedding.embed(observations), features[:, 2:])
    assert np.all(embedding_norms(task_embedding) <= 1.0 + 1e-6)


def test_task_embedding_clips_norm_at_lookup():
    task_embedding = TaskEmbedding(N_TASKS, 4, nnx.Rngs(0))
    task_embedding.task_embeddings[...] = jnp.array(
        [[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.3, 0.4]]
    )
    observations = make_observations([0, 1, 2])

    embedding = task_embedding.embed(observations)

    assert_allclose(embedding[0], [0.6, 0.8, 0.0, 0.0], rtol=1e-6)
    assert_array_equal(embedding[1:], task_embedding.task_embeddings[1:])

    def loss(task_embedding):
        return jnp.sum(task_embedding.embed(observations))

    grads = nnx.grad(loss)(task_embedding)
    assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(grads))


@pytest.mark.parametrize("task_id", [0.5, -1.0, N_TASKS, float("nan")])
def test_invalid_task_ids_raise(task_id):
    task_embedding = TaskEmbedding(N_TASKS, 4, nnx.Rngs(0))
    observations = make_observations([0, task_id])

    with pytest.raises(ValueError, match=f"got {task_id}"):
        task_embedding(observations)


@pytest.mark.parametrize(
    "task_id", [-1.0, N_TASKS, 0.5, -0.4, 1.5, float("nan")]
)
def test_invalid_task_ids_give_nan_in_jit(task_id):
    task_embedding = TaskEmbedding(N_TASKS, 4, nnx.Rngs(0))
    observations = make_observations([0, task_id])

    embedding = nnx.jit(lambda m, x: m.embed(x))(task_embedding, observations)

    assert np.all(np.isfinite(embedding[0]))
    assert np.all(np.isnan(embedding[1]))


def test_captured_observations_in_jit():
    task_embedding = TaskEmbedding(N_TASKS, 4, nnx.Rngs(0))
    observations = np.asarray(make_observations([0, 2, 0.5]))

    # The NumPy observations are constants, not arguments
    embedding = nnx.jit(lambda m: m.embed(observations))(task_embedding)

    assert_allclose(
        embedding[:2], task_embedding.embed(observations[:2]), rtol=1e-6
    )
    assert np.all(np.isnan(embedding[2]))


@pytest.mark.parametrize("max_norm", [0.0, np.inf])
def test_finite_gradients_for_extreme_norm_limits(max_norm):
    task_embedding = TaskEmbedding(N_TASKS, 4, nnx.Rngs(0), max_norm=max_norm)
    # A long, a zero, and a short embedding
    table = jnp.array(
        [[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.3, 0.4]]
    )
    task_embedding.task_embeddings[...] = table
    observations = make_observations([0, 1, 2])

    def loss(task_embedding):
        return jnp.sum(task_embedding(observations))

    grads = nnx.grad(loss)(task_embedding)

    assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(grads))
    # Without a limit, the embeddings stay; with a limit of 0, they vanish
    expected = table if max_norm > 0 else jnp.zeros_like(table)
    assert_allclose(task_embedding.embed(observations), expected, atol=1e-6)


def test_single_task_with_unbatched_observation():
    task_embedding = TaskEmbedding(1, 4, nnx.Rngs(0))

    assert task_embedding(make_observations([0])[0]).shape == (6,)


def test_mixed_batch_equals_row_wise():
    q_net = make_q_net()
    observations = make_observations([0, 2, 1, 0, 2])

    q_values = q_net(observations)

    for observation, q_value in zip(observations, q_values, strict=True):
        assert_allclose(q_net(observation), q_value, rtol=1e-6, atol=1e-6)
    # Same features with different tasks
    same_features = observations[:1].at[0, 0].set(1)
    assert not np.allclose(q_net(same_features), q_values[:1])


def test_target_matches_online_after_hard_update():
    q_net = make_q_net()
    q_target_net = nnx.clone(q_net)
    optimizer = nnx.Optimizer(
        q_net,
        optax.chain(optax.sgd(0.1), limit_task_embedding_norm(1.0)),
        wrt=nnx.Param,
    )
    observations = make_observations(np.arange(N_TASKS).repeat(2))
    sgd_step(optimizer, q_net, observations)
    assert not np.allclose(q_net(observations), q_target_net(observations))

    hard_target_net_update(q_net, q_target_net)

    assert_array_equal(q_net(observations), q_target_net(observations))


def test_limit_task_embedding_norm():
    observations = make_observations(np.arange(N_TASKS).repeat(2))
    q_nets = []
    for tx in (
        optax.sgd(10.0),
        optax.chain(optax.sgd(10.0), limit_task_embedding_norm(1.0)),
    ):
        q_net = make_q_net()
        sgd_step(nnx.Optimizer(q_net, tx, wrt=nnx.Param), q_net, observations)
        q_nets.append(q_net)
    unlimited, limited = q_nets

    assert np.all(embedding_norms(unlimited.layers[0]) > 1.1)
    assert_allclose(embedding_norms(limited.layers[0]), 1.0, atol=1e-6)
    # The directions of the embeddings and the other parameters are kept
    assert_allclose(
        limited.layers[0].task_embeddings[...],
        clip_embedding_norm(unlimited.layers[0].task_embeddings[...], 1.0),
        atol=1e-6,
    )
    for a, b in zip(
        jax.tree.leaves(nnx.state(unlimited.layers[1])),
        jax.tree.leaves(nnx.state(limited.layers[1])),
        strict=True,
    ):
        assert_array_equal(a, b)


def test_limit_task_embedding_norm_with_split_parameters():
    # Parameters from nnx.split instead of nnx.Optimizer
    graphdef, params = nnx.split(make_q_net(), nnx.Param)
    tx = optax.chain(optax.sgd(100.0), limit_task_embedding_norm(1.0))
    grads = jax.tree.map(lambda param: -jnp.ones_like(param), params)

    updates, _ = tx.update(grads, tx.init(params), params)
    q_net = nnx.merge(graphdef, optax.apply_updates(params, updates))

    assert_allclose(embedding_norms(q_net.layers[0]), 1.0, atol=1e-6)


@pytest.mark.parametrize("max_norm", [-1.0, np.nan])
def test_invalid_max_norm_raises(max_norm):
    with pytest.raises(ValueError, match="at least 0"):
        TaskEmbedding(N_TASKS, 4, nnx.Rngs(0), max_norm=max_norm)
    with pytest.raises(ValueError, match="at least 0"):
        limit_task_embedding_norm(max_norm)


def test_limit_task_embedding_norm_requires_task_embeddings():
    # E.g., chained to the optimizer of the policy instead of the encoder
    linear = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    tx = optax.chain(optax.sgd(0.1), limit_task_embedding_norm(1.0))
    with pytest.raises(ValueError, match="no task embeddings"):
        nnx.Optimizer(linear, tx, wrt=nnx.Param)


def test_limit_task_embedding_norm_requires_parameters():
    tx = limit_task_embedding_norm(1.0)
    updates = {"task_embeddings": jnp.ones((2, 3))}
    with pytest.raises(ValueError, match="requires the parameters"):
        tx.update(updates, tx.init(updates))


def test_one_compilation_for_all_tasks():
    q_net = make_q_net()
    n_traces = 0

    @nnx.jit
    def q_values(q_net, observations):
        nonlocal n_traces
        n_traces += 1
        return q_net(observations)

    for task_ids in ([0, 0], [1, 1], [2, 0]):
        q_values(q_net, make_observations(task_ids))

    assert n_traces == 1


def test_ddqn_with_task_embedding_under_uts():
    def set_length(env, context):
        env.unwrapped.length = context[0]

    task_set = DiscreteTaskSet(
        gym.make("CartPole-v1"),
        set_length,
        np.array([[0.25], [0.5], [1.0]]),
        context_aware=True,
        context="task_id",
    )
    env = task_set.get_task(0)
    q_net = create_mlp_with_task_embedding(
        n_tasks=len(task_set),
        task_embedding_dim=4,
        n_features=env.observation_space.shape[0],
        n_outputs=int(env.action_space.n),
        hidden_nodes=[16],
        activation="relu",
        rngs=nnx.Rngs(0),
    )
    initial_embedding = q_net.layers[0].task_embeddings[...]
    optimizer = nnx.Optimizer(
        q_net,
        optax.chain(optax.adam(1e-2), limit_task_embedding_norm(1.0)),
        wrt=nnx.Param,
    )
    replay_buffer = MultiTaskReplayBuffer(
        ReplayBuffer(buffer_size=1_000, discrete_actions=True), len(task_set)
    )
    train_st = partial(
        train_ddqn,
        q_net=q_net,
        optimizer=optimizer,
        q_target_net=nnx.clone(q_net),
        batch_size=16,
        update_frequency=1,
        target_update_frequency=50,
    )

    train_uts(
        task_set,
        train_st,
        total_timesteps=300,
        warmup_episodes=1,
        replay_buffer=replay_buffer,
        progress_bar=False,
    )

    for task_id, buffer in enumerate(replay_buffer.buffers):
        observations = buffer.buffer["observation"][: len(buffer)]
        assert len(observations) > 0
        assert np.all(observations[:, 0] == task_id)
    # Mixed batches train the embeddings of all tasks
    assert np.all(
        np.any(q_net.layers[0].task_embeddings[...] != initial_embedding, 1)
    )
    assert np.all(embedding_norms(q_net.layers[0]) <= 1.0 + 1e-6)


def make_encoder():
    return ModelBasedMTEncoder(
        n_tasks=N_TASKS,
        task_embedding_dim=4,
        n_state_features=3,
        n_action_features=1,
        n_bins=5,
        zs_dim=8,
        za_dim=6,
        zsa_dim=8,
        hidden_nodes=[16],
        activation="elu",
        rngs=nnx.Rngs(0),
    )


def encoder_outputs(encoder, observations, actions):
    zs = encoder.encode_zs(observations)
    return (
        zs,
        encoder.encode_zsa(zs, actions),
        *encoder.model_head(zs, actions),
    )


def test_encoder_mixed_batch_equals_row_wise():
    encoder = make_encoder()
    observations = make_observations([0, 2, 1, 0, 2])
    actions = jnp.linspace(-1.0, 1.0, len(observations))[:, jnp.newaxis]

    outputs = encoder_outputs(encoder, observations, actions)

    for i in range(len(observations)):
        row_outputs = encoder_outputs(
            encoder, observations[i, jnp.newaxis], actions[i, jnp.newaxis]
        )
        for output, row_output in zip(outputs, row_outputs, strict=True):
            assert_allclose(row_output[0], output[i], rtol=1e-5, atol=1e-6)
    # The task embedding is passed on in zs, zsa, and the predicted next zs
    embedding = encoder.task_embedding.embed(observations)
    for output in (outputs[0], outputs[1], outputs[3]):
        assert_array_equal(output[:, -4:], embedding)


def test_encoder_target_matches_online_after_hard_update():
    encoder = make_encoder()
    encoder_target = nnx.clone(encoder)
    optimizer = nnx.Optimizer(
        encoder,
        optax.chain(optax.sgd(0.1), limit_task_embedding_norm(1.0)),
        wrt=nnx.Param,
    )
    observations = make_observations(np.arange(N_TASKS).repeat(2))
    actions = jnp.zeros((len(observations), 1))

    def loss(encoder):
        return jnp.sum(
            encoder.model_head(encoder.encode_zs(observations), actions)[2]
        )

    optimizer.update(encoder, nnx.grad(loss)(encoder))
    assert not np.allclose(
        encoder.encode_zs(observations), encoder_target.encode_zs(observations)
    )

    hard_target_net_update(encoder, encoder_target)

    for output, target_output in zip(
        encoder_outputs(encoder, observations, actions),
        encoder_outputs(encoder_target, observations, actions),
        strict=True,
    ):
        assert_array_equal(output, target_output)


def test_encoder_latent_state_without_normalization():
    encoder = make_encoder()
    observations = make_observations([0, 2, 1])

    zs = encoder.encode_zs(observations, normalize=False)

    embedding = encoder.task_embedding.embed(observations)
    assert_array_equal(
        zs[:, :8],
        encoder.zs(jnp.concatenate((observations[:, 1:], embedding), axis=-1)),
    )
    assert_array_equal(zs[:, 8:], embedding)


@pytest.mark.parametrize("normalize_targets", [True, False])
def test_encoder_dynamics_loss_compares_latent_states(normalize_targets):
    encoder = make_encoder()
    encoder_target = nnx.clone(encoder)
    embeddings = encoder.task_embedding.task_embeddings[...]
    encoder_target.task_embedding.task_embeddings[...] = -embeddings
    task_ids = [0, 2, 1, 0]
    observations = jnp.stack(
        [make_observations(task_ids, seed) for seed in range(3)], axis=1
    )
    rng = np.random.default_rng(0)
    Batch = namedtuple(
        "Batch",
        ["observation", "action", "reward", "next_observation", "terminated"],
    )
    batch = Batch(
        observation=observations[:, :-1],
        action=jnp.asarray(rng.normal(size=(4, 2, 1)), jnp.float32),
        reward=jnp.asarray(rng.normal(size=(4, 2)), jnp.float32),
        next_observation=observations[:, 1:],
        terminated=jnp.zeros((4, 2)),
    )

    _, (dynamics_loss, *_) = model_based_encoder_loss(
        encoder,
        encoder_target,
        make_two_hot_bins(n_bin_edges=5),
        batch,
        encoder_horizon=2,
        dynamics_weight=1.0,
        reward_weight=1.0,
        done_weight=1.0,
        environment_terminates=True,
        normalize_targets=normalize_targets,
    )

    expected_loss = 0.0
    zs = encoder.encode_zs(batch.observation[:, 0])
    for t in range(2):
        _, zs, _ = encoder.model_head(zs, batch.action[:, t])
        target_zs = encoder_target.encode_zs(
            batch.next_observation[:, t], normalize=normalize_targets
        )
        expected_loss += jnp.mean(jnp.square(zs[:, :8] - target_zs[:, :8]))
    assert_allclose(dynamics_loss, expected_loss, rtol=1e-5)


def make_mt_mrq_task_set():
    def set_gravity(env, context):
        env.unwrapped.g = context[0]

    return DiscreteTaskSet(
        gym.make("Pendulum-v1"),
        set_gravity,
        np.array([[5.0], [10.0], [15.0]]),
        context_aware=True,
        context="task_id",
    )


def make_mt_mrq_state(env):
    return create_mt_mrq_state(
        env,
        n_tasks=N_TASKS,
        task_embedding_dim=4,
        policy_hidden_nodes=[8],
        q_hidden_nodes=[8],
        encoder_n_bins=5,
        encoder_zs_dim=8,
        encoder_za_dim=8,
        encoder_zsa_dim=8,
        encoder_hidden_nodes=[8],
    )


def test_mt_mrq_encoder_optimizer_limits_task_embedding_norm():
    state = make_mt_mrq_state(make_mt_mrq_task_set().get_task(0))
    encoder = state.policy_with_encoder.encoder
    unlimited_encoder = nnx.clone(encoder)
    unlimited_optimizer = nnx.Optimizer(
        unlimited_encoder, optax.adamw(1e-4, weight_decay=1e-4), wrt=nnx.Param
    )

    def loss(encoder):
        # Pushes the embeddings outwards
        embeddings = encoder.task_embedding.task_embeddings[...]
        return -jnp.sum(jnp.square(embeddings))

    state.encoder_optimizer.update(encoder, nnx.grad(loss)(encoder))
    unlimited_optimizer.update(
        unlimited_encoder, nnx.grad(loss)(unlimited_encoder)
    )

    assert np.all(embedding_norms(unlimited_encoder.task_embedding) > 1 + 5e-5)
    assert np.all(embedding_norms(encoder.task_embedding) <= 1.0 + 1e-6)


def test_mrq_with_task_embedding_under_uts():
    task_set = make_mt_mrq_task_set()
    state = make_mt_mrq_state(task_set.get_task(0))
    encoder = state.policy_with_encoder.encoder
    initial_embedding = encoder.task_embedding.task_embeddings[...]
    replay_buffer = MultiTaskReplayBuffer(
        SubtrajectoryReplayBufferPER(1_000, horizon=5), len(task_set)
    )
    train_st = partial(
        train_mrq,
        policy_with_encoder=state.policy_with_encoder,
        encoder_optimizer=state.encoder_optimizer,
        policy_optimizer=state.policy_optimizer,
        q=state.q,
        q_optimizer=state.q_optimizer,
        the_bins=state.the_bins,
        q_target=nnx.clone(state.q),
        policy_with_encoder_target=nnx.clone(state.policy_with_encoder),
        reward_scales=RewardScales(),
        batch_size=8,
        learning_starts=100,
        target_delay=10,
    )

    train_uts(
        task_set,
        train_st,
        total_timesteps=3 * 200,
        warmup_episodes=1,
        replay_buffer=replay_buffer,
        progress_bar=False,
    )

    for task_id, buffer in enumerate(replay_buffer.buffers):
        observations = buffer.buffer["observation"][: len(buffer)]
        assert len(observations) > 0
        assert np.all(observations[:, 0] == task_id)
    # Mixed batches train the embeddings of all tasks
    embeddings = encoder.task_embedding.task_embeddings[...]
    assert np.all(np.any(embeddings != initial_embedding, 1))
    assert np.all(embedding_norms(encoder.task_embedding) <= 1.0 + 1e-6)


def test_mt_mrq_without_normalized_targets():
    env = make_mt_mrq_task_set().get_task(1)
    state = make_mt_mrq_state(env)
    encoder = state.policy_with_encoder.encoder
    initial_params = [
        np.array(p) for p in jax.tree.leaves(nnx.state(encoder, nnx.Param))
    ]

    train_mrq(
        env,
        state.policy_with_encoder,
        state.encoder_optimizer,
        state.policy_optimizer,
        state.q,
        state.q_optimizer,
        state.the_bins,
        seed=0,
        total_timesteps=30,
        target_delay=5,
        batch_size=8,
        learning_starts=20,
        normalize_targets=False,
        progress_bar=False,
    )

    params = jax.tree.leaves(nnx.state(encoder, nnx.Param))
    assert all(np.all(np.isfinite(p)) for p in params)
    assert not all(
        np.array_equal(p, initial_p)
        for p, initial_p in zip(params, initial_params, strict=True)
    )


@pytest.mark.parametrize(
    "context, n_tasks", [("parameters", N_TASKS), ("task_id", N_TASKS + 1)]
)
def test_mt_mrq_state_requires_task_id_observations(context, n_tasks):
    task_set = DiscreteTaskSet(
        gym.make("Pendulum-v1"),
        lambda env, context: None,
        np.array([[5.0], [10.0], [15.0]]),
        context_aware=True,
        context=context,
    )

    with pytest.raises(ValueError, match="must be a task ID"):
        create_mt_mrq_state(task_set.get_task(0), n_tasks)


def test_mt_mrq_state_uses_max_task_embedding_norm():
    env = make_mt_mrq_task_set().get_task(0)
    state = create_mt_mrq_state(
        env,
        n_tasks=N_TASKS,
        task_embedding_dim=4,
        max_task_embedding_norm=2.0,
        policy_hidden_nodes=[8],
        q_hidden_nodes=[8],
        encoder_n_bins=5,
        encoder_zs_dim=8,
        encoder_za_dim=8,
        encoder_zsa_dim=8,
        encoder_hidden_nodes=[8],
    )
    encoder = state.policy_with_encoder.encoder
    assert encoder.task_embedding.max_norm == 2.0
    encoder.task_embedding.task_embeddings[...] = jnp.full((N_TASKS, 4), 2.5)

    def loss(encoder):
        return 0.0 * jnp.sum(encoder.task_embedding.task_embeddings[...])

    state.encoder_optimizer.update(encoder, nnx.grad(loss)(encoder))

    assert_allclose(embedding_norms(encoder.task_embedding), 2.0, atol=1e-5)
