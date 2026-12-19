import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from rl_blox.blox.probabilistic_ensemble import GaussianMLPEnsemble


def ensemble_with_log_vars(log_vars):
    model = GaussianMLPEnsemble(3, False, 4, 3, [8], "swish", nnx.Rngs(0))
    log_var_head = model.ensemble.output_layers[1]
    log_var_head.kernel[...] = jnp.zeros_like(log_var_head.kernel[...])
    log_var_head.bias[...] = jnp.broadcast_to(
        jnp.asarray(log_vars), log_var_head.bias.shape
    )
    return model


@pytest.mark.parametrize("x_shape", [(4,), (5, 4)])
def test_base_distribution_has_one_variance_per_output(x_shape):
    model = ensemble_with_log_vars([-6.0, -2.0, 0.0])
    x = jax.random.normal(jax.random.key(0), x_shape)

    distribution = model.base_distribution(x, 1)

    _, log_vars = model(jnp.atleast_2d(x))
    assert distribution.batch_shape == x_shape[:-1]
    assert distribution.event_shape == (3,)
    np.testing.assert_allclose(
        distribution.variance(),
        jnp.exp(log_vars[1]).reshape(x_shape[:-1] + (3,)),
        rtol=1e-5,
    )


def test_base_predict_has_one_variance_per_output():
    model = ensemble_with_log_vars([-6.0, -2.0, 0.0])
    x = jax.random.normal(jax.random.key(0), (5, 4))

    mean, var = model.base_predict(x, 1)

    means, log_vars = model(x)
    assert mean.shape == (5, 3)
    assert var.shape == (5, 3)
    np.testing.assert_allclose(mean, means[1], rtol=1e-5)
    np.testing.assert_allclose(var, jnp.exp(log_vars[1]), rtol=1e-5)
