import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from rl_blox.algorithm.pets import create_pets_state, train_pets, ts_inf
from rl_blox.algorithm.pets_reward_models import pendulum_reward
from rl_blox.blox.probabilistic_ensemble import GaussianMLPEnsemble


def test_pets(pendulum_env):

    dynamics_model = create_pets_state(pendulum_env, seed=0)
    train_pets(
        pendulum_env,
        pendulum_reward,
        dynamics_model,
        plan_horizon=25,
        n_particles=20,
        n_samples=400,
        total_timesteps=10,
    )


def test_ts_inf_samples_each_output_with_its_variance():
    model = GaussianMLPEnsemble(3, False, 4, 3, [8], "swish", nnx.Rngs(0))
    log_var_head = model.ensemble.output_layers[1]
    log_var_head.kernel[...] = jnp.zeros_like(log_var_head.kernel[...])
    log_var_head.bias[...] = jnp.broadcast_to(
        jnp.array([-6.0, -2.0, 0.0]), log_var_head.bias.shape
    )
    n_particles = 4000
    keys = jax.random.split(jax.random.key(0), (1, n_particles))
    model_indices = jnp.zeros(n_particles, dtype=int)
    actions = jnp.zeros((1, 1, 1))
    obs = jnp.array([0.5, -0.5, 1.0])

    trajectories = ts_inf(keys, model_indices, actions, obs, model)

    assert trajectories.shape == (1, n_particles, 2, 3)
    _, log_vars = model(jnp.hstack((obs, 0.0))[jnp.newaxis])
    np.testing.assert_allclose(
        jnp.std(trajectories[0, :, 1] - obs, axis=0),
        jnp.exp(0.5 * log_vars[0, 0]),
        rtol=0.05,
    )


def test_train_pets_continues_from_the_reset_observation():
    env = gym.make("Pendulum-v1")
    dynamics_model = create_pets_state(env, seed=0, hidden_nodes=(8,))

    result = train_pets(
        env,
        pendulum_reward,
        dynamics_model,
        plan_horizon=2,
        n_particles=2,
        n_samples=4,
        n_opt_iter=1,
        seed=0,
        buffer_size=1_000,
        total_timesteps=203,
        learning_starts=1_000,
        progress_bar=False,
    )
    env.close()

    buffer = result.replay_buffer.buffer
    observation = np.asarray(buffer["observation"][:203])
    next_observation = np.asarray(buffer["next_observation"][:203])
    reference_env = gym.make("Pendulum-v1")
    reference_env.reset(seed=0)
    second_reset_observation, _ = reference_env.reset()
    reference_env.close()
    # Pendulum-v1 truncates its episodes after 200 steps
    np.testing.assert_array_equal(observation[1:200], next_observation[:199])
    np.testing.assert_array_equal(observation[200], second_reset_observation)
    np.testing.assert_array_equal(observation[201:], next_observation[200:202])
