import gymnasium as gym
import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from numpy.testing import assert_allclose

from rl_blox.blox.function_approximator.gaussian_mlp import GaussianMLP
from rl_blox.blox.function_approximator.policy_head import (
    GaussianPolicy,
    GaussianTanhPolicy,
)


@pytest.mark.parametrize("tanh", [False, True])
def test_gaussian_policy_entropy_sums_over_action_components(tanh):
    net = GaussianMLP(True, 3, 2, [8], "relu", nnx.Rngs(0))
    if tanh:
        policy = GaussianTanhPolicy(net, gym.spaces.Box(-2.0, 2.0, (2,)))
    else:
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
