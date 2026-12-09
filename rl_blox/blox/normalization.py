import jax.numpy as jnp
from flax import nnx


class RunningStatistic(nnx.Variable):
    """Statistic of an empirical normalization, not trained by gradients."""


class EmpiricalNormalization(nnx.Module):
    r"""Normalize inputs with their empirical mean and standard deviation.

    Mean and variance are updated with batches of inputs, combining the
    statistics of the batch with the previous ones (Chan et al.). The output
    is

    .. math::

        \frac{x - \mu}{\sigma + \epsilon}.

    Parameters
    ----------
    n_features : int
        Number of features.

    eps : float, optional
        Added to the standard deviation for numerical stability.
    """

    mean: RunningStatistic
    """Empirical mean."""

    var: RunningStatistic
    """Empirical variance."""

    count: RunningStatistic
    """Number of samples seen so far."""

    def __init__(self, n_features: int, eps: float = 1e-2):
        self.eps = eps
        self.mean = RunningStatistic(jnp.zeros(n_features))
        self.var = RunningStatistic(jnp.ones(n_features))
        self.count = RunningStatistic(jnp.zeros(()))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return (x - self.mean[...]) / (jnp.sqrt(self.var[...]) + self.eps)

    def update(self, x: jnp.ndarray):
        """Update statistics with a batch.

        Parameters
        ----------
        x : array, shape (batch_size, n_features)
            Batch of inputs.
        """
        batch_count = x.shape[0]
        batch_mean = jnp.mean(x, axis=0)
        batch_var = jnp.var(x, axis=0)

        count = self.count[...]
        new_count = count + batch_count
        rate = batch_count / new_count
        delta = batch_mean - self.mean[...]
        self.mean[...] = self.mean[...] + rate * delta
        self.var[...] = (
            self.var[...] * (1.0 - rate)
            + batch_var * rate
            + rate * (1.0 - rate) * delta**2
        )
        self.count[...] = new_count
