import jax
import jax.numpy as jnp
from flax import nnx
from numpy.testing import assert_allclose, assert_array_equal

from rl_blox.blox.function_approximator.gaussian_mlp import GaussianMLP
from rl_blox.blox.function_approximator.policy_head import GaussianPolicy


def test_gaussian_mlp_with_state_independent_std():
    net = GaussianMLP(
        True, 3, 2, [8], "relu", nnx.Rngs(0), state_independent_std=True
    )
    net.log_std[...] = jnp.array([-0.5, 0.25])
    x = jax.random.normal(jax.random.key(0), (5, 3))

    mean, log_var = net(x)

    assert mean.shape == (5, 2)
    assert_array_equal(log_var, jnp.tile(jnp.array([-1.0, 0.5]), (5, 1)))
    mean, log_var = net(x[0])
    assert mean.shape == (2,)
    assert_array_equal(log_var, jnp.array([-1.0, 0.5]))


def test_gaussian_mlp_learns_the_state_independent_log_std():
    policy = GaussianPolicy(
        GaussianMLP(
            True, 3, 2, [8], "relu", nnx.Rngs(0), state_independent_std=True
        )
    )
    observations = jax.random.normal(jax.random.key(0), (5, 3))
    actions = jax.random.normal(jax.random.key(1), (5, 2))

    grad = nnx.grad(lambda p: p.log_probability(observations, actions).sum())(
        policy
    )

    # d log N(a; m, exp(s)) / ds = ((a - m) / exp(s))^2 - 1, with s = 0
    assert_allclose(
        grad.net.log_std[...],
        jnp.sum((actions - policy(observations)) ** 2 - 1.0, axis=0),
        rtol=1e-5,
    )
