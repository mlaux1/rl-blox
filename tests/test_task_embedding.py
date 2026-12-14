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
from rl_blox.algorithm.mrq import train_mrq
from rl_blox.algorithm.uniform_task_sampling import train_uts
from rl_blox.blox.embedding.task_embedding import (
    ModelBasedMTEncoder,
    MTMLPQNetwork,
    clip_embedding_norm,
    create_mt_mrq_state,
    limit_task_embedding_norm,
)
from rl_blox.blox.multitask import DiscreteTaskSet
from rl_blox.blox.replay_buffer import (
    MultiTaskReplayBuffer,
    ReplayBuffer,
    SubtrajectoryReplayBufferPER,
)
from rl_blox.blox.target_net import hard_target_net_update

N_TASKS = 3


def make_q_net(seed=0, n_tasks=N_TASKS):
    return MTMLPQNetwork(
        n_tasks=n_tasks,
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


def embedding_norms(q_net):
    return jnp.linalg.norm(q_net._task_embedding.embedding[...], axis=-1)


@nnx.jit
def sgd_step(optimizer, q_net, observations):
    def loss(q_net):
        return -jnp.sum(q_net(observations))

    optimizer.update(q_net, nnx.grad(loss)(q_net))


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
        optax.chain(optax.sgd(0.1), limit_task_embedding_norm()),
        wrt=nnx.Param,
    )
    observations = make_observations(np.arange(N_TASKS).repeat(2))
    sgd_step(optimizer, q_net, observations)
    assert not np.allclose(q_net(observations), q_target_net(observations))

    hard_target_net_update(q_net, q_target_net)

    assert_array_equal(q_net(observations), q_target_net(observations))


def test_embedding_norm_is_limited_at_init():
    assert np.all(embedding_norms(make_q_net()) <= 1.0 + 1e-6)


def test_limit_task_embedding_norm():
    observations = make_observations(np.arange(N_TASKS).repeat(2))
    q_nets = []
    for tx in (
        optax.sgd(10.0),
        optax.chain(optax.sgd(10.0), limit_task_embedding_norm()),
    ):
        q_net = make_q_net()
        sgd_step(nnx.Optimizer(q_net, tx, wrt=nnx.Param), q_net, observations)
        q_nets.append(q_net)
    unlimited, limited = q_nets

    assert np.all(embedding_norms(unlimited) > 1.1)
    assert_allclose(embedding_norms(limited), 1.0, atol=1e-6)
    # The directions of the embeddings and the other parameters are kept
    assert_allclose(
        limited._task_embedding.embedding[...],
        clip_embedding_norm(unlimited._task_embedding.embedding[...], 1.0),
        atol=1e-6,
    )
    for a, b in zip(
        jax.tree.leaves(nnx.state(unlimited._q)),
        jax.tree.leaves(nnx.state(limited._q)),
        strict=True,
    ):
        assert_array_equal(a, b)


def test_limit_task_embedding_norm_requires_parameters():
    tx = limit_task_embedding_norm()
    updates = {"embedding": jnp.ones((2, 3))}
    with pytest.raises(ValueError, match="requires the parameters"):
        tx.update(updates, tx.init(updates))


def test_lookup_clips_embedding_norm():
    q_net = make_q_net()
    q_net._task_embedding.embedding[...] = jnp.array(
        [[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.3, 0.4]]
    )
    observations = make_observations([0, 1, 2])

    embedding = q_net.task_embedding(observations)

    assert_allclose(embedding[0], [0.6, 0.8, 0.0, 0.0], rtol=1e-6)
    assert_array_equal(embedding[1:], q_net._task_embedding.embedding[1:])

    def loss(q_net):
        return jnp.sum(q_net(observations))

    grads = nnx.grad(loss)(q_net)
    assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(grads))


@pytest.mark.parametrize("task_id", [0.5, -1.0, N_TASKS])
def test_invalid_task_ids_raise(task_id):
    q_net = make_q_net()
    observations = make_observations([0, task_id])

    with pytest.raises(ValueError, match=f"got {task_id}"):
        q_net(observations)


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


def test_single_task_with_unbatched_observation():
    q_net = make_q_net(n_tasks=1)

    assert q_net(make_observations([0])[0]).shape == (2,)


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
    q_net = MTMLPQNetwork(
        n_tasks=len(task_set),
        task_embedding_dim=4,
        n_features=env.observation_space.shape[0],
        n_outputs=int(env.action_space.n),
        hidden_nodes=[16],
        activation="relu",
        rngs=nnx.Rngs(0),
    )
    initial_embedding = q_net._task_embedding.embedding[...]
    optimizer = nnx.Optimizer(
        q_net,
        optax.chain(optax.adam(1e-2), limit_task_embedding_norm()),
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
        np.any(q_net._task_embedding.embedding[...] != initial_embedding, 1)
    )
    assert np.all(embedding_norms(q_net) <= 1.0 + 1e-6)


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
    embedding = encoder.task_embedding(observations)
    for output in (outputs[0], outputs[1], outputs[3]):
        assert_array_equal(output[:, -4:], embedding)


def test_encoder_target_matches_online_after_hard_update():
    encoder = make_encoder()
    encoder_target = nnx.clone(encoder)
    optimizer = nnx.Optimizer(
        encoder,
        optax.chain(optax.sgd(0.1), limit_task_embedding_norm()),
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
        return -jnp.sum(jnp.square(encoder._task_embedding.embedding[...]))

    state.encoder_optimizer.update(encoder, nnx.grad(loss)(encoder))
    unlimited_optimizer.update(
        unlimited_encoder, nnx.grad(loss)(unlimited_encoder)
    )

    assert np.all(embedding_norms(unlimited_encoder) > 1.0 + 5e-5)
    assert np.all(embedding_norms(encoder) <= 1.0 + 1e-6)


def test_mrq_with_task_embedding_under_uts():
    task_set = make_mt_mrq_task_set()
    state = make_mt_mrq_state(task_set.get_task(0))
    encoder = state.policy_with_encoder.encoder
    initial_embedding = encoder._task_embedding.embedding[...]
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
    assert np.all(
        np.any(encoder._task_embedding.embedding[...] != initial_embedding, 1)
    )
    assert np.all(embedding_norms(encoder) <= 1.0 + 1e-6)
