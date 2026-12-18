import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from numpy.testing import assert_allclose

from rl_blox.blox.function_approximator.gaussian_mlp import GaussianMLP
from rl_blox.blox.function_approximator.policy_head import (
    GaussianPolicy,
    GaussianTanhPolicy,
)


def test_gaussian_policy_entropy_sums_over_action_components():
    net = GaussianMLP(True, 3, 2, [8], "relu", nnx.Rngs(0))
    policy = GaussianPolicy(net)
    observations = jax.random.normal(jax.random.key(0), (5, 3))

    entropy = policy.entropy(observations)

    _, log_var = net(observations)
    log_std = jnp.clip(0.5 * log_var, -20.0, 2.0)
    expected_entropy = jnp.sum(
        0.5 * jnp.log(2.0 * jnp.pi * jnp.e) + log_std, axis=-1
    )
    assert entropy.shape == (5,)
    assert_allclose(entropy, expected_entropy, rtol=1e-5)


def make_tanh_policy(n_action_features, low=-2.0, high=2.0):
    net = GaussianMLP(True, 3, n_action_features, [8], "relu", nnx.Rngs(0))
    action_space = gym.spaces.Box(low, high, (n_action_features,))
    return GaussianTanhPolicy(net, action_space)


def test_gaussian_tanh_policy_samples_actions_within_the_bounds():
    policy = make_tanh_policy(2, low=-1.0, high=1.0)
    observations = jax.random.normal(jax.random.key(0), (1000, 3))

    actions = policy.sample(observations, jax.random.key(1))

    assert actions.shape == (1000, 2)
    assert jnp.all(jnp.abs(actions) <= 1.0)


def test_gaussian_tanh_policy_log_probability_matches_sample_and_log_prob():
    policy = make_tanh_policy(2)
    observations = jax.random.normal(jax.random.key(0), (10, 3))

    actions, log_probs = policy.sample_and_log_prob(
        observations, jax.random.key(1)
    )

    assert log_probs.shape == (10,)
    assert_allclose(
        policy.log_probability(observations, actions), log_probs, atol=1e-3
    )


def test_gaussian_tanh_policy_log_probability_is_a_density_on_the_bounds():
    policy = make_tanh_policy(1)
    observations = jax.random.normal(jax.random.key(0), (3, 3))
    actions = jnp.linspace(-2.0, 2.0, 200_001)[:, jnp.newaxis]

    for observation in observations:
        log_probs = policy.log_probability(
            jnp.broadcast_to(observation, (len(actions), 3)), actions
        )
        integral = jnp.trapezoid(jnp.exp(log_probs), actions[:, 0])
        assert_allclose(integral, 1.0, atol=1e-2)


def test_gaussian_tanh_policy_log_probability_is_finite_at_the_bounds():
    policy = make_tanh_policy(2)
    observations = jax.random.normal(jax.random.key(0), (2, 3))
    actions = jnp.array([[-2.0, -2.0], [2.0, 2.0]])

    assert jnp.all(jnp.isfinite(policy.log_probability(observations, actions)))


class _ConstantGaussianNet(nnx.Module):
    def __init__(self, mean, log_var):
        self.mean = mean
        self.log_var = log_var

    def __call__(self, observation):
        shape = observation.shape[:-1] + (1,)
        return jnp.full(shape, self.mean), jnp.full(shape, self.log_var)


def test_gaussian_tanh_policy_log_prob_of_saturated_actions():
    # u ~ N(9, exp(-20)^2), so tanh(u) rounds to 1 in float32
    policy = GaussianTanhPolicy(
        _ConstantGaussianNet(9.0, -40.0), gym.spaces.Box(-1.0, 1.0, (1,))
    )
    observations = jnp.zeros((1000, 3))

    actions, log_probs = policy.sample_and_log_prob(
        observations, jax.random.key(0)
    )

    # log N(u) is at most 20 - log(2 pi) / 2, reached at u = 9, and
    # -log(1 - tanh(9)^2) = 2 (9 - log 2 + log(1 + exp(-18)))
    max_log_prob = (
        20.0
        - 0.5 * np.log(2.0 * np.pi)
        + 2.0 * (9.0 - np.log(2.0) + np.log1p(np.exp(-18.0)))
    )
    assert jnp.all(actions == 1.0)
    assert jnp.all(log_probs <= max_log_prob + 1e-4)
    assert_allclose(jnp.max(log_probs), max_log_prob, atol=1e-3)


def test_gaussian_tanh_policy_entropy_is_not_implemented():
    policy = make_tanh_policy(2)

    with pytest.raises(NotImplementedError):
        policy.entropy(jnp.zeros((5, 3)))
