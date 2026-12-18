import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from rl_blox.algorithm.a2c import (
    collect_trajectories,
    prepare_a2c_batch,
    train_a2c,
)
from rl_blox.algorithm.reinforce import create_policy_gradient_continuous_state
from rl_blox.blox.gae import compute_gae


def make_envs(env_id, num_envs, autoreset_mode, max_episode_steps=None):
    return gym.vector.SyncVectorEnv(
        [
            lambda: gym.make(env_id, max_episode_steps=max_episode_steps)
            for _ in range(num_envs)
        ],
        autoreset_mode=autoreset_mode,
    )


def make_state(env):
    return create_policy_gradient_continuous_state(
        env, policy_hidden_nodes=[8], value_network_hidden_nodes=[8], seed=0
    )


@pytest.mark.parametrize("num_envs, steps_per_update", [(1, 5), (2, 5), (1, 1)])
def test_a2c(inverted_pendulum_env, num_envs, steps_per_update):
    envs = make_envs(
        inverted_pendulum_env.spec.id,
        num_envs,
        gym.vector.AutoresetMode.SAME_STEP,
    )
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


def test_train_a2c_requires_same_step_autoreset():
    envs = make_envs("Pendulum-v1", 2, gym.vector.AutoresetMode.NEXT_STEP)
    state = make_state(gym.make("Pendulum-v1"))

    with pytest.raises(ValueError, match="SAME_STEP"):
        train_a2c(envs, *state, total_timesteps=10, progress_bar=False)
    envs.close()


def test_collect_trajectories_stores_the_last_observation_of_episodes():
    envs = make_envs(
        "Pendulum-v1",
        1,
        gym.vector.AutoresetMode.SAME_STEP,
        max_episode_steps=3,
    )
    observation, _ = envs.reset(seed=0)
    state = make_state(gym.make("Pendulum-v1"))
    rollout_buffer, _, _, _ = collect_trajectories(
        envs,
        state.policy,
        jax.random.key(0),
        jnp.asarray(observation),
        steps_per_update=5,
    )
    envs.close()

    # replay the episode with the same actions in a single environment
    env = gym.make("Pendulum-v1", max_episode_steps=3)
    env.reset(seed=0)
    buffer = rollout_buffer.buffer
    next_observations = [env.step(buffer["actions"][t, 0])[0] for t in range(3)]
    assert_array_equal(buffer["truncations"][:, 0], [0, 0, 1, 0, 0])
    assert_allclose(buffer["next_obs"][:3, 0], next_observations, rtol=1e-6)
    # the next episode starts with a new observation
    assert not np.allclose(buffer["obs"][3, 0], buffer["next_obs"][2, 0])
    assert_allclose(buffer["next_obs"][3, 0], buffer["obs"][4, 0])


@pytest.mark.parametrize("num_envs", [1, 2])
def test_prepare_a2c_batch_bootstraps_from_the_next_observations(num_envs):
    envs = make_envs(
        "Pendulum-v1",
        num_envs,
        gym.vector.AutoresetMode.SAME_STEP,
        max_episode_steps=3,
    )
    observation, _ = envs.reset(seed=0)
    state = make_state(gym.make("Pendulum-v1"))
    rollout_buffer, _, _, _ = collect_trajectories(
        envs,
        state.policy,
        jax.random.key(0),
        jnp.asarray(observation),
        steps_per_update=5,
    )
    envs.close()

    _, _, advantages, returns = prepare_a2c_batch(
        rollout_buffer,
        state.value_function,
        envs.single_action_space,
        gamma=0.9,
        lmbda=0.8,
    )

    buffer = rollout_buffer.buffer
    assert buffer["truncations"][2].all()
    advantages = advantages.reshape(5, num_envs)
    returns = returns.reshape(5, num_envs)
    for i in range(num_envs):
        values = state.value_function(jnp.asarray(buffer["obs"][:, i]))[:, 0]
        next_values = state.value_function(
            jnp.asarray(buffer["next_obs"][:, i])
        )[:, 0]
        expected = compute_gae(
            jnp.asarray(buffer["rewards"][:, i]),
            values,
            next_values,
            jnp.asarray(buffer["terminations"][:, i]),
            jnp.asarray(buffer["truncations"][:, i]),
            gamma=0.9,
            lmbda=0.8,
        )
        assert_allclose(advantages[:, i], expected.advantages, rtol=1e-5)
        assert_allclose(returns[:, i], expected.returns, rtol=1e-5)
