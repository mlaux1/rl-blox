import jax.numpy as jnp


def categorical_projection(
    next_probs: jnp.ndarray,
    rewards: jnp.ndarray,
    bootstrap: jnp.ndarray,
    discount: jnp.ndarray,
    v_min: float,
    v_max: float,
) -> jnp.ndarray:
    r"""Project the distributional Bellman target onto a fixed support.

    The support consists of ``n_atoms`` equidistant atoms
    :math:`z_i = v_{min} + i \Delta z` with
    :math:`\Delta z = (v_{max} - v_{min}) / (n_{atoms} - 1)`. Each atom of the
    next state's distribution is moved to
    :math:`\hat{z}_j = \texttt{clip}(r + b \gamma z_j, v_{min}, v_{max})`
    (:math:`b` is ``bootstrap``, :math:`\gamma` is ``discount``) and its
    probability mass is split linearly between the two neighboring atoms [1]_:

    .. math::

        (\Phi p)_i = \sum_j p_j \max(0, 1 - |\hat{z}_j - z_i| / \Delta z)

    Parameters
    ----------
    next_probs : array, shape (batch_size, n_atoms)
        Probabilities of the atoms in the next state.

    rewards : array, shape (batch_size,)
        (n-step) rewards.

    bootstrap : array, shape (batch_size,)
        1 if we bootstrap from the next state, 0 if it is terminal.

    discount : array, shape (batch_size,) or float
        Discount factor for the next state, e.g., :math:`\gamma^n` for n-step
        returns.

    v_min : float
        Smallest value of the support.

    v_max : float
        Largest value of the support.

    Returns
    -------
    target_probs : array, shape (batch_size, n_atoms)
        Projected target distribution.

    References
    ----------
    .. [1] Bellemare, M. G., Dabney, W., Munos, R. (2017). A Distributional
       Perspective on Reinforcement Learning. In Proceedings of the 34th
       International Conference on Machine Learning, PMLR 70:449-458.
       https://proceedings.mlr.press/v70/bellemare17a.html

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> next_probs = jnp.array([[0.0, 1.0, 0.0]])
    >>> categorical_projection(
    ...     next_probs, jnp.array([0.5]), jnp.array([1.0]), 1.0, -1.0, 1.0)
    Array([[0. , 0.5, 0.5]], dtype=float32)
    """
    n_atoms = next_probs.shape[-1]
    delta_z = (v_max - v_min) / (n_atoms - 1)
    support = jnp.linspace(v_min, v_max, n_atoms)
    discount = jnp.broadcast_to(discount, rewards.shape)
    target_z = (
        rewards[:, jnp.newaxis]
        + (bootstrap * discount)[:, jnp.newaxis] * support[jnp.newaxis]
    )
    target_z = jnp.clip(target_z, v_min, v_max)
    b = (target_z - v_min) / delta_z
    lower = jnp.clip(jnp.floor(b), 0, n_atoms - 1)
    upper_weight = b - lower
    lower = lower.astype(jnp.int32)
    upper = jnp.minimum(lower + 1, n_atoms - 1)

    batch_size = next_probs.shape[0]
    offset = (jnp.arange(batch_size) * n_atoms)[:, jnp.newaxis]
    projected = jnp.zeros(batch_size * n_atoms, dtype=next_probs.dtype)
    projected = projected.at[(lower + offset).ravel()].add(
        (next_probs * (1.0 - upper_weight)).ravel()
    )
    projected = projected.at[(upper + offset).ravel()].add(
        (next_probs * upper_weight).ravel()
    )
    return projected.reshape(batch_size, n_atoms)


def categorical_value(
    probs: jnp.ndarray, v_min: float, v_max: float
) -> jnp.ndarray:
    """Expected value of a categorical distribution over a fixed support.

    Parameters
    ----------
    probs : array, shape (..., n_atoms)
        Probabilities of the atoms.

    v_min : float
        Smallest value of the support.

    v_max : float
        Largest value of the support.

    Returns
    -------
    value : array, shape (...)
        Expected value.
    """
    support = jnp.linspace(v_min, v_max, probs.shape[-1])
    return jnp.sum(probs * support, axis=-1)
