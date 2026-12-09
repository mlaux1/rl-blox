import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_array_almost_equal

from rl_blox.blox.normalization import EmpiricalNormalization


def test_empirical_normalization():
    rng = np.random.default_rng(0)
    x = rng.normal([1.0, -2.0], [3.0, 0.5], size=(300, 2))
    normalizer = EmpiricalNormalization(2, eps=0.0)
    for batch in np.split(x, [10, 50, 200]):
        normalizer.update(jnp.asarray(batch))
    assert_array_almost_equal(normalizer.mean[...], x.mean(axis=0), decimal=4)
    assert_array_almost_equal(normalizer.var[...], x.var(axis=0), decimal=3)
    y = normalizer(jnp.asarray(x))
    assert_array_almost_equal(y.mean(axis=0), np.zeros(2), decimal=4)
    assert_array_almost_equal(y.std(axis=0), np.ones(2), decimal=3)
