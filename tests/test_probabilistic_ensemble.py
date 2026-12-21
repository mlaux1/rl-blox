import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from rl_blox.blox.probabilistic_ensemble import (
    GaussianMLPEnsemble,
    train_ensemble,
)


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


def test_train_ensemble_shuffles_with_keys_that_are_not_split(monkeypatch):
    model = GaussianMLPEnsemble(3, True, 4, 3, [8], "swish", nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
    X = jax.random.normal(jax.random.key(1), (20, 4))
    Y = jax.random.normal(jax.random.key(2), (20, 3))
    split_keys = []
    permutation_keys = []
    split = jax.random.split
    permutation = jax.random.permutation

    def recording_split(key, *args, **kwargs):
        split_keys.append(np.asarray(jax.random.key_data(key)).tobytes())
        return split(key, *args, **kwargs)

    def recording_permutation(key, *args, **kwargs):
        permutation_keys.append(np.asarray(jax.random.key_data(key)).tobytes())
        return permutation(key, *args, **kwargs)

    monkeypatch.setattr(jax.random, "split", recording_split)
    monkeypatch.setattr(jax.random, "permutation", recording_permutation)

    train_ensemble(
        model,
        optimizer,
        0.7,
        X,
        Y,
        n_epochs=3,
        batch_size=4,
        key=jax.random.key(0),
    )

    assert len(permutation_keys) == 3
    assert not set(permutation_keys) & set(split_keys)
