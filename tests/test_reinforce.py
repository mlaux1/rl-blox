import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from numpy.testing import assert_array_equal

from rl_blox.algorithm.reinforce import (
    create_policy_gradient_continuous_state,
    discounted_reward_to_go,
    reinforce_gradient,
    sample_trajectories,
    train_reinforce,
)
from rl_blox.blox.function_approximator.gaussian_mlp import GaussianMLP
from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.function_approximator.policy_head import (
    GaussianPolicy,
    SoftmaxPolicy,
)


def test_reinforce(inverted_pendulum_env):
    reinforce_state = create_policy_gradient_continuous_state(
        inverted_pendulum_env,
        policy_shared_head=True,
        policy_hidden_nodes=[64, 64],
        policy_learning_rate=3e-4,
        value_network_hidden_nodes=[256, 256],
        value_network_learning_rate=1e-2,
        seed=42,
    )

    train_reinforce(
        inverted_pendulum_env,
        reinforce_state.policy,
        reinforce_state.policy_optimizer,
        reinforce_state.value_function,
        reinforce_state.value_function_optimizer,
        seed=42,
        total_timesteps=10,
    )


def test_reinforce_baseline_requires_one_value_per_sample():
    policy = SoftmaxPolicy(MLP(3, 2, [8], "relu", nnx.Rngs(0)))
    value_function = MLP(3, 1, [8], "relu", nnx.Rngs(1))
    observations = jax.random.normal(jax.random.key(0), (4, 3))

    with pytest.raises(AssertionError, match="shape"):
        reinforce_gradient(
            policy,
            lambda o: value_function(o)[:, 0],
            observations,
            jnp.array([0, 1, 1, 0]),
            jnp.ones(4),
        )


def test_data_collection_discrete(cart_pole_env):
    seed = 42
    cart_pole_env.reset(seed=seed)
    key = jax.random.key(seed)
    policy = SoftmaxPolicy(
        MLP(
            cart_pole_env.observation_space.shape[0],
            int(cart_pole_env.action_space.n),
            [32, 32],
            "swish",
            nnx.Rngs(seed),
        )
    )
    total_steps = 100
    dataset = sample_trajectories(
        cart_pole_env, policy, key, None, False, total_steps
    )
    assert len(dataset) >= total_steps
    # regression test:
    assert dataset.average_return() == 20.8


def test_data_collection_continuous(inverted_pendulum_env):
    seed = 42
    inverted_pendulum_env.reset(seed=seed)
    key = jax.random.key(seed)
    policy = GaussianPolicy(
        GaussianMLP(
            True,
            inverted_pendulum_env.observation_space.shape[0],
            inverted_pendulum_env.action_space.shape[0],
            [32, 32],
            "swish",
            nnx.Rngs(seed),
        )
    )
    total_steps = 100
    dataset = sample_trajectories(
        inverted_pendulum_env, policy, key, None, False, total_steps
    )
    assert len(dataset) >= total_steps
    # regression test:
    assert dataset.average_return() == 5.8


def test_create_policy_gradient_continuous_state_state_independent_std(
    inverted_pendulum_env,
):
    state = create_policy_gradient_continuous_state(
        inverted_pendulum_env, policy_state_independent_std=True, seed=0
    )
    observations = jax.random.normal(jax.random.key(0), (5, 4))
    actions = jax.random.normal(jax.random.key(1), (5, 1))

    assert state.policy.net.state_independent_std
    _, log_var = state.policy.net(observations)
    assert_array_equal(log_var, jnp.zeros((5, 1)))
    grads = nnx.grad(
        lambda p: -p.log_probability(observations, actions).mean()
    )(state.policy)
    state.policy_optimizer.update(state.policy, grads)
    assert state.policy.net.log_std[0] != 0.0


def test_create_policy_gradient_continuous_state_positional_arguments(
    inverted_pendulum_env,
):
    state = create_policy_gradient_continuous_state(
        inverted_pendulum_env, True, [16, 8]
    )

    assert not state.policy.net.state_independent_std
    assert [layer.out_features for layer in state.policy.net.hidden_layers] == [
        16,
        8,
    ]


def test_discounted_reward_to_go():
    assert_array_equal(
        discounted_reward_to_go([1.0, 2.0, 3.0], 0.9), [5.23, 4.7, 3.0]
    )
