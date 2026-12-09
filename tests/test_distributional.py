import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_array_almost_equal

from rl_blox.blox.distributional import (
    categorical_projection,
    categorical_value,
)


def _reference_projection(probs, rewards, bootstrap, discount, v_min, v_max):
    """NumPy port of the projection in the original FastTD3 code."""
    batch_size, n_atoms = probs.shape
    delta_z = (v_max - v_min) / (n_atoms - 1)
    support = np.linspace(v_min, v_max, n_atoms)
    target_z = rewards[:, None] + bootstrap[:, None] * discount * support
    target_z = np.clip(target_z, v_min, v_max)
    b = (target_z - v_min) / delta_z
    lower = np.floor(b).astype(int)
    upper = np.ceil(b).astype(int)
    is_int = lower == upper
    lower = np.where(is_int & (lower > 0), lower - 1, lower)
    upper = np.where(is_int & (lower == 0), upper + 1, upper)
    proj = np.zeros_like(probs)
    for i in range(batch_size):
        np.add.at(proj[i], lower[i], probs[i] * (upper[i] - b[i]))
        np.add.at(proj[i], upper[i], probs[i] * (b[i] - lower[i]))
    return proj


def test_projection_matches_reference():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(51), size=64)
    rewards = rng.uniform(-3, 3, 64)
    bootstrap = (rng.uniform(size=64) > 0.2).astype(float)
    proj = categorical_projection(
        jnp.asarray(probs),
        jnp.asarray(rewards),
        jnp.asarray(bootstrap),
        0.97,
        -10.0,
        10.0,
    )
    expected = _reference_projection(probs, rewards, bootstrap, 0.97, -10, 10)
    assert_array_almost_equal(proj, expected, decimal=5)
    assert_array_almost_equal(proj.sum(axis=1), np.ones(64), decimal=5)


def test_projection_terminal_and_clipping():
    probs = jax.nn.softmax(jnp.zeros((3, 11)))
    proj = categorical_projection(
        probs, jnp.array([2.0, 100.0, -100.0]), jnp.zeros(3), 0.99, -5.0, 5.0
    )
    # terminal: all mass at the reward, clipped to the support
    assert_array_almost_equal(proj[:, 7], [1.0, 0.0, 0.0])
    assert_array_almost_equal(proj[:, 10], [0.0, 1.0, 0.0])
    assert_array_almost_equal(proj[:, 0], [0.0, 0.0, 1.0])
    assert_array_almost_equal(
        categorical_value(proj, -5.0, 5.0), [2.0, 5.0, -5.0]
    )


def test_projection_preserves_mean_inside_support():
    rng = np.random.default_rng(1)
    probs = jnp.asarray(rng.dirichlet(np.ones(101), size=16))
    rewards = jnp.asarray(rng.uniform(-0.5, 0.5, 16))
    proj = categorical_projection(probs, rewards, jnp.ones(16), 0.5, -10, 10)
    assert_array_almost_equal(
        categorical_value(proj, -10, 10),
        rewards + 0.5 * categorical_value(probs, -10, 10),
        decimal=4,
    )
