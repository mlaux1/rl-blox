import gymnasium as gym
import numpy as np

from rl_blox.algorithm.fast_td3 import create_fast_td3_state, train_fast_td3
from rl_blox.logging.logger import MemoryLogger


def test_fast_td3():
    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=4,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    state = create_fast_td3_state(
        envs,
        policy_hidden_nodes=[16],
        q_hidden_nodes=[32],
        n_atoms=11,
        v_min=-100.0,
        v_max=0.0,
        seed=0,
    )
    logger = MemoryLogger()
    steps = []
    result = train_fast_td3(
        envs,
        *state,
        total_timesteps=4 * 210,
        n_steps=3,
        batch_size=64,
        buffer_size=100,
        logger=logger,
        log_interval=50,
        callback=lambda step, policy: steps.append(step),
        callback_interval=100,
        progress_bar=False,
    )
    envs.close()
    assert result.global_step == 840
    assert steps == [400, 800, 840]
    assert int(result.replay_buffer.n_added) == 210
    returns = logger.get_stat("return", x_key="step")[1]
    assert len(returns) == 1  # all episodes end at step 200
    action = result.policy(np.zeros((5, 3), dtype=np.float32))
    assert action.shape == (5, 1)
    assert np.all(np.abs(action) <= 2.0)


def test_fast_td3_bfloat16():
    import jax.numpy as jnp

    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    state = create_fast_td3_state(
        envs,
        policy_hidden_nodes=[16],
        q_hidden_nodes=[32],
        n_atoms=11,
        compute_dtype=jnp.bfloat16,
    )
    result = train_fast_td3(
        envs, *state, total_timesteps=40, batch_size=16, progress_bar=False
    )
    envs.close()
    action = result.policy(np.zeros((3, 3), dtype=np.float32))
    assert action.dtype == jnp.float32
    logits1, _ = result.q(jnp.zeros((3, 3)), jnp.zeros((3, 1)))
    assert logits1.dtype == jnp.float32
    assert result.q.q1.output_layer.kernel[...].dtype == jnp.float32
