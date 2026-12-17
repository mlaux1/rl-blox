import gymnasium as gym
import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from rl_blox.algorithm.a2c import (
    collect_trajectories,
    prepare_a2c_batch,
    train_a2c,
)
from rl_blox.algorithm.reinforce import create_policy_gradient_continuous_state
from rl_blox.blox.gae import compute_gae


@pytest.mark.parametrize("num_envs, steps_per_update", [(1, 5), (2, 5), (1, 1)])
def test_a2c(inverted_pendulum_env, num_envs, steps_per_update):
    env_id = inverted_pendulum_env.spec.id

    def make_env():
        return gym.make(env_id)

    envs = gym.vector.SyncVectorEnv([make_env for _ in range(num_envs)])
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)

    ac_state = create_policy_gradient_continuous_state(
        inverted_pendulum_env,
        policy_shared_head=True,
        policy_hidden_nodes=[32, 32],
        policy_learning_rate=3e-4,
        value_network_hidden_nodes=[128, 128],
        value_network_learning_rate=1e-2,
        seed=42,
    )

    train_a2c(
        envs,
        ac_state.policy,
        ac_state.policy_optimizer,
        ac_state.value_function,
        ac_state.value_function_optimizer,
        seed=42,
        total_timesteps=50,
        steps_per_update=steps_per_update,
    )

    envs.close()


@pytest.mark.parametrize("num_envs", [1, 2])
def test_prepare_a2c_batch_computes_gae_per_env(num_envs):
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make("Pendulum-v1") for _ in range(num_envs)]
    )
    observation, _ = envs.reset(seed=0)
    state = create_policy_gradient_continuous_state(
        gym.make("Pendulum-v1"),
        policy_hidden_nodes=[8],
        value_network_hidden_nodes=[8],
        seed=0,
    )
    rollout_buffer, last_observation, _, _ = collect_trajectories(
        envs,
        state.policy,
        jax.random.key(0),
        jnp.asarray(observation),
        steps_per_update=4,
    )
    envs.close()

    _, _, advantages, returns = prepare_a2c_batch(
        rollout_buffer,
        state.value_function,
        last_observation,
        envs.single_action_space,
        gamma=0.9,
        lmbda=0.8,
    )

    buffer = rollout_buffer.buffer
    advantages = advantages.reshape(4, num_envs)
    returns = returns.reshape(4, num_envs)
    for i in range(num_envs):
        values = state.value_function(jnp.asarray(buffer["obs"][:, i]))[:, 0]
        last_value = state.value_function(last_observation[i : i + 1])[0, 0]
        expected = compute_gae(
            jnp.asarray(buffer["rewards"][:, i]),
            values,
            jnp.append(values[1:], last_value),
            jnp.asarray(buffer["terminations"][:, i]),
            jnp.asarray(buffer["truncations"][:, i]),
            gamma=0.9,
            lmbda=0.8,
        )
        assert_allclose(advantages[:, i], expected.advantages, rtol=1e-5)
        assert_allclose(returns[:, i], expected.returns, rtol=1e-5)
