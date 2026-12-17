import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from numpy.testing import assert_almost_equal

from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.losses import (
    ddqn_loss,
    huber_discrete_action_value_loss,
    masked_mse_loss,
    mse_value_loss,
    nature_dqn_loss,
)


@pytest.mark.parametrize("n_samples", [1, 4])
def test_mse_value_loss(n_samples):
    v = MLP(3, 1, [8], "relu", rngs=nnx.Rngs(0))
    observations = jax.random.normal(jax.random.key(0), (n_samples, 3))
    targets = jnp.arange(n_samples, dtype=jnp.float32)

    loss = mse_value_loss(observations, targets, v)

    expected_loss = 0.5 * jnp.mean((v(observations)[:, 0] - targets) ** 2)
    assert_almost_equal(loss, expected_loss, decimal=6)


def test_mse_value_loss_requires_one_value_per_sample():
    v = MLP(3, 1, [8], "relu", rngs=nnx.Rngs(0))
    observations = jax.random.normal(jax.random.key(0), (4, 3))

    with pytest.raises(AssertionError, match="shape"):
        mse_value_loss(observations, jnp.zeros(4), lambda o: v(o)[:, 0])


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


class TableQ(nnx.Module):
    """Action values of observation i are row i of a table."""

    def __init__(self, values):
        self.values = nnx.Param(jnp.asarray(values))

    def __call__(self, observation):
        return self.values[...][observation[:, 0].astype(int)]


# The selected actions have the values 0.5, 3 and -2, so with targets of 0,
# the errors are 0.5 (quadratic part) and 3 and -2 (linear part).
Q_VALUES = [[0.0, 0.5], [0.0, 3.0], [-2.0, 0.0]]
OBSERVATIONS = jnp.arange(3.0)[:, jnp.newaxis]
ACTIONS = jnp.array([1, 1, 0])
HUBER_LOSS = (0.5 * 0.5**2 + (3.0 - 0.5) + (2.0 - 0.5)) / 3
CLIPPED_ERROR_GRADIENT = [[0.0, 0.5 / 3], [0.0, 1.0 / 3], [-1.0 / 3, 0.0]]


def test_huber_discrete_action_value_loss():
    q = TableQ(Q_VALUES)

    def loss(q):
        return huber_discrete_action_value_loss(
            OBSERVATIONS, ACTIONS, jnp.zeros(3), q
        )

    (value, q_mean), grads = nnx.value_and_grad(loss, has_aux=True)(q)
    assert_almost_equal(value, HUBER_LOSS)
    assert_almost_equal(q_mean, 0.5)
    assert_almost_equal(jax.tree.leaves(grads)[0], CLIPPED_ERROR_GRADIENT)


def test_huber_discrete_action_value_loss_delta():
    q = TableQ(Q_VALUES)
    value, _ = huber_discrete_action_value_loss(
        OBSERVATIONS, ACTIONS, jnp.zeros(3), q, delta=2.0
    )
    assert_almost_equal(value, (0.5 * 0.5**2 + 2.0 * (3.0 - 1.0) + 2.0) / 3)


@pytest.mark.parametrize("loss", [nature_dqn_loss, ddqn_loss])
def test_dqn_loss_with_target_net_clips_the_td_error_in_the_gradient(loss):
    q = TableQ(Q_VALUES)
    q_target = TableQ(jnp.zeros((3, 2)))
    # the targets are the rewards because the target network predicts 0
    batch = (OBSERVATIONS, ACTIONS, jnp.zeros(3), OBSERVATIONS, jnp.zeros(3))

    (value, _), grads = nnx.value_and_grad(loss, has_aux=True)(
        q, q_target, batch
    )
    assert_almost_equal(value, HUBER_LOSS)
    assert_almost_equal(jax.tree.leaves(grads)[0], CLIPPED_ERROR_GRADIENT)


@pytest.mark.parametrize("loss", [nature_dqn_loss, ddqn_loss])
def test_dqn_loss_with_target_net_huber_delta(loss):
    q = TableQ(Q_VALUES)
    q_target = TableQ(jnp.zeros((3, 2)))
    batch = (OBSERVATIONS, ACTIONS, jnp.zeros(3), OBSERVATIONS, jnp.zeros(3))
    value, _ = loss(q, q_target, batch, huber_delta=2.0)
    assert_almost_equal(value, (0.5 * 0.5**2 + 2.0 * (3.0 - 1.0) + 2.0) / 3)
