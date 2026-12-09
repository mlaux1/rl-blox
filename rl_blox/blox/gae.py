from collections import namedtuple

import jax
import jax.numpy as jnp


@jax.jit
def compute_gae(
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    next_values: jnp.ndarray,
    terminations: jnp.ndarray,
    truncations: jnp.ndarray,
    gamma: float = 0.99,
    lmbda: float = 0.95,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute Generalized Advantage Estimation (GAE).

    The inputs are the steps of one environment in temporal order. For
    vectorized environments, vmap this function over the environments. The
    end of the arrays ends the advantage recursion, and the last step
    bootstraps from its next value unless it terminated.

    Parameters
    ----------
    rewards : array, shape (n_steps,)
        Rewards per step.

    values : array, shape (n_steps,)
        Predicted values of the observations.

    next_values : array, shape (n_steps,)
        Predicted values of the next observations.

    terminations : array, shape (n_steps,)
        Flags indicating episode termination per step. The value of the next
        observation is not used after a termination.

    truncations : array, shape (n_steps,)
        Flags indicating episode truncation per step, e.g., by a time limit.
        The step still bootstraps from the value of its next observation.
        Advantages are not accumulated across terminations or truncations.

    gamma : float, optional
        Discount factor for rewards.

    lmbda : float, optional
        Smoothing factor for bias-variance trade-off.

    Returns
    -------
    advantages : array, shape (n_steps,)
        Advantage estimates per step.

    returns : array, shape (n_steps,)
        Computed returns per step.
    """
    terminations = jnp.asarray(terminations, dtype=jnp.float32)
    dones = jnp.logical_or(terminations, truncations).astype(jnp.float32)

    def calc_advantage_per_step(next_advantage, inputs):
        reward, value, next_value, termination, done = inputs
        delta = reward + gamma * next_value * (1 - termination) - value
        advantage = delta + gamma * lmbda * (1 - done) * next_advantage
        # Carried to the previous step and stored as this step's output
        return advantage, advantage

    _, advantages = jax.lax.scan(
        calc_advantage_per_step,
        0.0,
        (
            rewards[::-1],
            values[::-1],
            next_values[::-1],
            terminations[::-1],
            dones[::-1],
        ),
    )
    advantages = advantages[::-1]
    returns = advantages + values
    return namedtuple("GAE", ["advantages", "returns"])(advantages, returns)
