import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_array_almost_equal

from rl_blox.blox.parallel_replay_buffer import (
    create_parallel_replay_buffer,
    parallel_buffer_add,
    parallel_buffer_sample,
)


def _fill(buffer, n_steps, terminated_at=(), truncated_at=()):
    for t in range(n_steps):
        obs = jnp.full((2, 1), float(t))
        buffer = parallel_buffer_add(
            buffer,
            obs,
            jnp.full((2, 1), float(t)),
            jnp.full(2, float(t)),
            obs + 0.5,
            jnp.full(2, t in terminated_at),
            jnp.full(2, t in truncated_at),
        )
    return buffer


def _check_nstep(batch, gamma, n, terminated_at, truncated_at, n_added):
    for o, r, next_o, boot, disc in zip(
        batch.observation[:, 0],
        batch.reward,
        batch.next_observation[:, 0],
        batch.bootstrap,
        batch.discount,
        strict=True,
    ):
        t = int(o)
        expected_r, k = 0.0, 0
        while True:
            expected_r += gamma**k * (t + k)
            end = t + k in terminated_at or t + k in truncated_at
            k += 1
            if end or k == n:
                break
        last = t + k - 1
        assert last < n_added
        assert abs(float(r) - expected_r) < 1e-4
        assert float(next_o) == last + 0.5
        assert float(boot) == (0.0 if last in terminated_at else 1.0)
        assert abs(float(disc) - gamma**k) < 1e-6


def test_nstep_sampling_with_episode_ends():
    terminated_at, truncated_at = (3,), (7,)
    buffer = create_parallel_replay_buffer(20, 2, 1, 1)
    buffer = _fill(buffer, 12, terminated_at, truncated_at)
    batch = parallel_buffer_sample(buffer, jax.random.key(0), 64, 3, 0.9)
    assert batch.observation.shape == (128, 1)
    _check_nstep(batch, 0.9, 3, terminated_at, truncated_at, 12)


def test_nstep_sampling_wraps_around():
    buffer = create_parallel_replay_buffer(8, 2, 1, 1)
    buffer = _fill(buffer, 13, terminated_at=(10,))
    batch = parallel_buffer_sample(buffer, jax.random.key(1), 128, 3, 0.9)
    starts = np.unique(np.asarray(batch.observation[:, 0]).astype(int))
    # oldest stored step is 5, newest window start is 13 - 3 = 10
    assert starts.min() >= 5 and starts.max() <= 10
    _check_nstep(batch, 0.9, 3, (10,), (), 13)


def test_one_step_sampling():
    buffer = create_parallel_replay_buffer(8, 2, 1, 1)
    buffer = _fill(buffer, 4, terminated_at=(2,))
    batch = parallel_buffer_sample(buffer, jax.random.key(2), 32, 1, 0.99)
    assert_array_almost_equal(batch.reward, batch.observation[:, 0])
    assert_array_almost_equal(batch.discount, np.full(64, 0.99))
