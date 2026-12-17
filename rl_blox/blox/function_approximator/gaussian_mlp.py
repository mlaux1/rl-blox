from collections.abc import Callable

import chex
import jax.numpy as jnp
from flax import nnx


class GaussianMLP(nnx.Module):
    """Neural network that predicts a Gaussian distribution.

    The MLP will map inputs x to mean and log variance.

    Parameters
    ----------
    shared_head : bool
        All nodes of the last hidden layer are connected to mean AND log_var.

    n_features : int
        Number of features.

    n_outputs : int
        Number of output components.

    hidden_nodes : list[int]
        Numbers of hidden nodes of the MLP.

    activation : str
        Activation function. Has to be the name of a function defined in the
        flax.nnx module.

    rngs : nnx.Rngs
        Random number generator.

    state_independent_std : bool, default=False
        Predict only the mean and learn the log standard deviation as a
        parameter that doesn't depend on the input, e.g., the state of a
        policy. It starts at 0, and the log variance is twice its value.
        ``shared_head`` is ignored.
    """

    shared_head: bool
    """All nodes of the last hidden layer are connected to mean AND log_var."""

    state_independent_std: bool
    """The log standard deviation is a parameter."""

    n_outputs: int
    """Number of output components."""

    activation: Callable[[jnp.ndarray], jnp.ndarray]
    """Activation function."""

    hidden_layers: nnx.List
    """Hidden layers."""

    output_layers: nnx.List
    """Output layers."""

    log_std: nnx.Param[jnp.ndarray] | None
    """Log standard deviation if it doesn't depend on the input."""

    def __init__(
        self,
        shared_head: bool,
        n_features: int,
        n_outputs: int,
        hidden_nodes: list[int],
        activation: str,
        rngs: nnx.Rngs,
        state_independent_std: bool = False,
    ):
        chex.assert_scalar_positive(n_features)
        chex.assert_scalar_positive(n_outputs)

        self.shared_head = shared_head
        self.state_independent_std = state_independent_std
        self.n_outputs = n_outputs
        self.activation = getattr(nnx, activation)

        hidden_layers = []
        n_in = n_features
        for n_out in hidden_nodes:
            hidden_layers.append(nnx.Linear(n_in, n_out, rngs=rngs))
            n_in = n_out
        self.hidden_layers = nnx.List(hidden_layers)

        output_layers = []
        if state_independent_std:
            output_layers.append(nnx.Linear(n_in, n_outputs, rngs=rngs))
        elif shared_head:
            output_layers.append(nnx.Linear(n_in, 2 * n_outputs, rngs=rngs))
        else:
            output_layers.append(nnx.Linear(n_in, n_outputs, rngs=rngs))
            output_layers.append(nnx.Linear(n_in, n_outputs, rngs=rngs))
        self.output_layers = nnx.List(output_layers)

        if state_independent_std:
            self.log_std = nnx.Param(jnp.zeros(n_outputs))
        else:
            self.log_std = None

    def __call__(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        for layer in self.hidden_layers:
            x = self.activation(layer(x))

        if self.state_independent_std:
            mean = self.output_layers[0](x)
            log_var = jnp.broadcast_to(2.0 * self.log_std[...], mean.shape)
        elif self.shared_head:
            y = self.output_layers[0](x)
            mean, log_var = jnp.split(y, (self.n_outputs,), axis=-1)
        else:
            mean = self.output_layers[0](x)
            log_var = self.output_layers[1](x)

        return mean, log_var
