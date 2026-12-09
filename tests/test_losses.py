import jax.numpy as jnp
from numpy.testing import assert_almost_equal

from rl_blox.blox.losses import masked_mse_loss


def test_masked_mse_loss_features():
    predictions = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    targets = jnp.zeros((2, 2))
    mask = jnp.array([1.0, 0.0])
    assert_almost_equal(masked_mse_loss(predictions, targets, mask), 5.0 / 4.0)


def test_masked_mse_loss_one_dimensional():
    predictions = jnp.array([1.0, 2.0, 3.0])
    targets = jnp.zeros(3)
    mask = jnp.array([1.0, 1.0, 0.0])
    # masked samples contribute 0, the mean is over all samples
    assert_almost_equal(masked_mse_loss(predictions, targets, mask), 5.0 / 3.0)
