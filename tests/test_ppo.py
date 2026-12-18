import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from numpy.testing import assert_allclose, assert_array_equal

from rl_blox.algorithm import ppo
from rl_blox.algorithm.ppo import (
    collect_trajectories,
    ppo_loss,
    train_ppo,
    update_ppo,
)
from rl_blox.algorithm.reinforce import create_policy_gradient_continuous_state
from rl_blox.blox.function_approximator.gaussian_mlp import GaussianMLP
from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.function_approximator.policy_head import (
    GaussianTanhPolicy,
    SoftmaxPolicy,
)


def test_ppo(cart_pole_envs):
    seed = 42

    features = cart_pole_envs.observation_space.shape[1]
    actions = int(cart_pole_envs.single_action_space.n)

    actor = MLP(
        features,
        actions,
        [10],
        "relu",
        nnx.Rngs(seed),
    )
    actor = SoftmaxPolicy(actor)

    critic = MLP(
        features,
        1,
        [10],
        "relu",
        nnx.Rngs(seed),
    )

    optimizer_actor = nnx.Optimizer(actor, optax.rprop(0.0003), wrt=nnx.Param)
    optimizer_critic = nnx.Optimizer(critic, optax.rprop(0.0003), wrt=nnx.Param)

    actor, critic, optimizer_actor, optimizer_critic = train_ppo(
        cart_pole_envs,
        actor,
        critic,
        optimizer_actor,
        optimizer_critic,
        iterations=5,
    )


@pytest.mark.parametrize("state_independent_std", [False, True])
def test_ppo_continuous(state_independent_std):
    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    state = create_policy_gradient_continuous_state(
        envs,
        policy_state_independent_std=state_independent_std,
        policy_hidden_nodes=[8],
        value_network_hidden_nodes=[8],
        seed=0,
    )
    actor = state.policy

    train_ppo(
        envs,
        actor,
        state.value_function,
        nnx.Optimizer(actor, optax.adam(1e-3), wrt=nnx.Param),
        state.value_function_optimizer,
        iterations=2,
        batch_size=8,
        progress_bar=False,
    )
    envs.close()


def make_ppo_loss_inputs():
    actor = SoftmaxPolicy(MLP(3, 2, [8], "relu", nnx.Rngs(0)))
    rng = np.random.default_rng(0)
    observations = jnp.asarray(rng.normal(size=(5, 3)), jnp.float32)
    actions = jnp.asarray([0, 1, 1, 0, 1])
    logps = actor.log_probability(observations, actions)
    advantages = jnp.asarray(rng.normal(size=5), jnp.float32)
    returns = jnp.asarray(rng.normal(size=5), jnp.float32)
    return actor, logps, observations, actions, advantages, returns


def test_ppo_value_loss_compares_each_value_with_its_return():
    actor, logps, observations, actions, advantages, returns = (
        make_ppo_loss_inputs()
    )
    critic = MLP(3, 1, [8], "relu", nnx.Rngs(1))

    loss = ppo_loss(
        actor,
        critic,
        logps,
        observations,
        actions,
        advantages,
        returns,
        value_weight=0.25,
        entropy_weight=0.01,
    )

    # the probability ratios are 1, so the policy loss is -mean(advantages)
    values = critic(observations)[:, 0]
    expected_loss = (
        -jnp.mean(advantages)
        + 0.25 * jnp.mean((returns - values) ** 2)
        - 0.01 * jnp.mean(actor.entropy(observations))
    )
    assert_allclose(loss, expected_loss, rtol=1e-5)


def test_ppo_loss_computes_the_entropy_only_with_entropy_weight():
    net = GaussianMLP(True, 3, 1, [8], "relu", nnx.Rngs(0))
    actor = GaussianTanhPolicy(net, gym.spaces.Box(-1.0, 1.0, (1,)))
    critic = MLP(3, 1, [8], "relu", nnx.Rngs(1))
    observations = jnp.zeros((5, 3))
    actions = jnp.zeros((5, 1))
    logps = actor.log_probability(observations, actions)
    args = (actor, critic, logps, observations, actions, jnp.ones(5))

    assert jnp.isfinite(ppo_loss(*args, jnp.ones(5)))
    with pytest.raises(NotImplementedError):
        ppo_loss(*args, jnp.ones(5), entropy_weight=0.01)


def test_ppo_requires_critic_outputs_with_one_column():
    actor, logps, observations, actions, advantages, returns = (
        make_ppo_loss_inputs()
    )
    mlp = MLP(3, 1, [8], "relu", nnx.Rngs(1))

    with pytest.raises(AssertionError, match="shape"):
        ppo_loss(
            actor,
            lambda observations: mlp(observations)[:, 0],
            logps,
            observations,
            actions,
            advantages,
            returns,
        )


class _ZeroActor:
    def sample(self, obs, key):
        return jnp.zeros((obs.shape[0], 1))


def _critic(obs):
    # value depends on the observation, so a wrong bootstrap is visible
    obs = jnp.asarray(obs)
    return 10.0 * obs[:, :1] + obs[:, 1:2] + 3.0 * obs[:, 2:3]


class _ActionRewardEnv(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, np.float32), {}

    def step(self, action):
        # the reward is the action that the environment receives
        return np.zeros(1, np.float32), float(action[0]), False, False, {}


class _ConstantActor:
    def sample(self, obs, key):
        return jnp.array([[3.0], [-0.5]])


def test_collect_trajectories_clips_actions_to_the_bounds():
    envs = gym.vector.SyncVectorEnv(
        [_ActionRewardEnv, _ActionRewardEnv],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs, _ = envs.reset(seed=0)
    traj = collect_trajectories(
        envs,
        _ConstantActor(),
        lambda obs: jnp.zeros((len(obs), 1)),
        jax.random.key(0),
        batch_size=2,
        last_observation=obs,
    )
    envs.close()

    assert_array_equal(traj.reward, [[1.0, -0.5], [1.0, -0.5]])
    assert_array_equal(traj.action[..., 0], [[3.0, -0.5], [3.0, -0.5]])


def test_collect_trajectories_episode_ends():
    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
        max_episode_steps=3,
    )
    obs, _ = envs.reset(seed=0)
    traj = collect_trajectories(
        envs,
        _ZeroActor(),
        _critic,
        jax.random.key(0),
        batch_size=5,
        last_observation=obs,
    )
    envs.close()

    # layout (n_steps, n_envs), flags as the environments give them
    assert traj.reward.shape == (5, 2)
    assert_array_equal(traj.truncated, [[0, 0], [0, 0], [1, 1], [0, 0], [0, 0]])
    assert not np.asarray(traj.terminated).any()

    # the value at the truncation is the one of the final observation, not of
    # the first observation of the next episode (stored at index 3)
    observation = np.asarray(traj.observation)
    next_value = np.asarray(traj.next_value)
    first_obs_of_next_episode = observation[3]
    assert not np.allclose(
        next_value[2], np.asarray(_critic(first_obs_of_next_episode))[:, 0]
    )
    # within an episode, the next value is the value of the next observation
    assert_allclose(
        next_value[0], np.asarray(_critic(observation[1]))[:, 0], rtol=1e-5
    )


def make_update_ppo_inputs(n_steps, n_envs, terminated):
    actor = SoftmaxPolicy(MLP(3, 2, [8], "relu", nnx.Rngs(0)))
    critic = MLP(3, 1, [8], "relu", nnx.Rngs(1))
    rng = np.random.default_rng(0)
    shape = (n_steps, n_envs)
    batch = (
        jnp.asarray(rng.normal(size=shape + (3,)), jnp.float32),
        jnp.asarray(rng.integers(0, 2, size=shape)),
        jnp.asarray(rng.normal(size=shape), jnp.float32),
        jnp.full(shape, terminated),
        jnp.zeros(shape, dtype=bool),
        jnp.asarray(rng.normal(size=shape), jnp.float32),
    )
    return (
        actor,
        critic,
        nnx.Optimizer(actor, optax.sgd(0.1), wrt=nnx.Param),
        nnx.Optimizer(critic, optax.sgd(0.1), wrt=nnx.Param),
    ) + batch


def test_minibatch_indices_shuffle_all_samples_in_each_epoch():
    indices = np.asarray(
        ppo._minibatch_indices(
            jax.random.key(0), n_samples=16, epochs=2, n_minibatches=4
        )
    )

    assert indices.shape == (8, 4)
    epoch1, epoch2 = indices[:4].ravel(), indices[4:].ravel()
    assert_array_equal(np.sort(epoch1), np.arange(16))
    assert_array_equal(np.sort(epoch2), np.arange(16))
    assert not np.array_equal(epoch1, epoch2)


def test_update_ppo_updates_once_per_minibatch():
    inputs = make_update_ppo_inputs(n_steps=8, n_envs=2, terminated=False)
    optimizer_actor, optimizer_critic = inputs[2], inputs[3]

    update_ppo(*inputs, jax.random.key(0), epochs=2, n_minibatches=4)

    assert optimizer_actor.step[...] == 8
    assert optimizer_critic.step[...] == 8


@pytest.mark.parametrize("n_minibatches", [3, 0, -2])
def test_update_ppo_requires_minibatches_of_equal_size(n_minibatches):
    inputs = make_update_ppo_inputs(n_steps=8, n_envs=2, terminated=False)

    with pytest.raises(ValueError, match=f"n_minibatches={n_minibatches}"):
        update_ppo(*inputs, jax.random.key(0), n_minibatches=n_minibatches)


def test_update_ppo_normalizes_advantages_of_at_least_two_samples():
    inputs = make_update_ppo_inputs(n_steps=8, n_envs=2, terminated=False)

    update_ppo(
        *inputs,
        jax.random.key(0),
        n_minibatches=16,
        normalize_advantages=False,
    )
    with pytest.raises(ValueError, match="at least 2 samples"):
        update_ppo(*inputs, jax.random.key(0), n_minibatches=16)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"n_minibatches": 0}, ValueError),
        ({"n_minibatches": 3}, ValueError),
        ({"n_minibatches": 16}, ValueError),
        ({"entropy_weight": 0.01}, NotImplementedError),
    ],
)
def test_train_ppo_checks_arguments_before_the_first_rollout(kwargs, error):
    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )

    def step(actions):
        raise AssertionError("train_ppo started a rollout")

    envs.step = step
    net = GaussianMLP(True, 3, 1, [8], "relu", nnx.Rngs(0))
    actor = GaussianTanhPolicy(net, envs.single_action_space)
    critic = MLP(3, 1, [8], "relu", nnx.Rngs(1))

    with pytest.raises(error):
        train_ppo(
            envs,
            actor,
            critic,
            nnx.Optimizer(actor, optax.adam(1e-3), wrt=nnx.Param),
            nnx.Optimizer(critic, optax.adam(1e-3), wrt=nnx.Param),
            iterations=1,
            batch_size=8,
            progress_bar=False,
            **kwargs,
        )
    envs.close()


@pytest.mark.parametrize("normalize_advantages", [False, True])
def test_update_ppo_normalizes_advantages(normalize_advantages):
    inputs = make_update_ppo_inputs(n_steps=1, n_envs=4, terminated=True)
    critic, observation, reward = inputs[1], inputs[4], inputs[6]
    values = critic(observation[0])[:, 0]

    loss = update_ppo(
        *inputs,
        jax.random.key(0),
        normalize_advantages=normalize_advantages,
    )

    # the episodes terminate after one step, so the advantages are
    # reward - value and the returns are the rewards; the probability ratios
    # of the first update are 1, so the policy loss is -mean(advantages)
    advantages = reward[0] - values
    value_loss = 0.5 * jnp.mean((reward[0] - values) ** 2)
    if normalize_advantages:
        assert_allclose(loss, value_loss, rtol=1e-5, atol=1e-6)
    else:
        assert_allclose(loss, -jnp.mean(advantages) + value_loss, rtol=1e-5)


def test_update_ppo_uses_gamma_and_gae_lambda():
    inputs = make_update_ppo_inputs(n_steps=2, n_envs=1, terminated=False)
    critic, observation, reward, next_value = (
        inputs[1],
        inputs[4],
        inputs[6],
        inputs[9],
    )
    values = critic(observation[:, 0])[:, 0]

    loss = update_ppo(
        *inputs,
        jax.random.key(0),
        gamma=0.5,
        gae_lambda=0.25,
        normalize_advantages=False,
    )

    deltas = reward[:, 0] + 0.5 * next_value[:, 0] - values
    advantages = jnp.array([deltas[0] + 0.5 * 0.25 * deltas[1], deltas[1]])
    # the returns are advantages + values, so the value errors are the
    # advantages
    expected_loss = -jnp.mean(advantages) + 0.5 * jnp.mean(advantages**2)
    assert_allclose(loss, expected_loss, rtol=1e-5)


def test_ppo_with_gaussian_tanh_policy_and_minibatches():
    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    net = GaussianMLP(True, 3, 1, [8], "relu", nnx.Rngs(0))
    actor = GaussianTanhPolicy(net, envs.single_action_space)
    critic = MLP(3, 1, [8], "relu", nnx.Rngs(1))

    train_ppo(
        envs,
        actor,
        critic,
        nnx.Optimizer(actor, optax.adam(1e-3), wrt=nnx.Param),
        nnx.Optimizer(critic, optax.adam(1e-3), wrt=nnx.Param),
        iterations=2,
        epochs=2,
        batch_size=8,
        n_minibatches=4,
        progress_bar=False,
    )
    envs.close()
