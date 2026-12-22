import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from rl_blox.algorithm import pets
from rl_blox.algorithm.pets import create_pets_state, train_pets, ts_inf
from rl_blox.algorithm.pets_reward_models import pendulum_reward
from rl_blox.blox import probabilistic_ensemble
from rl_blox.blox.probabilistic_ensemble import GaussianMLPEnsemble


def test_train_pets_fits_the_dynamics_and_plans(pendulum_env):
    dynamics_model = create_pets_state(
        pendulum_env, seed=0, hidden_nodes=(32, 32)
    )

    result = train_pets(
        pendulum_env,
        pendulum_reward,
        dynamics_model,
        plan_horizon=5,
        n_particles=5,
        n_samples=20,
        n_opt_iter=2,
        seed=0,
        buffer_size=1_000,
        total_timesteps=210,
        learning_starts=200,
        learning_starts_gradient_steps=100,
        progress_bar=False,
    )

    buffer = result.replay_buffer.buffer
    observations = buffer["observation"][:200]
    deltas = buffer["next_observation"][:200] - observations
    mean, _ = dynamics_model.model.aggregate(
        jnp.hstack((observations, buffer["action"][:200]))
    )
    model_error = np.mean(np.sum((mean - deltas) ** 2, axis=1))
    no_change_error = np.mean(np.sum(deltas**2, axis=1))
    assert model_error < 0.05 * no_change_error
    planned_actions = buffer["action"][200:210]
    assert np.all(planned_actions >= pendulum_env.action_space.low)
    assert np.all(planned_actions <= pendulum_env.action_space.high)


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


def test_pets_optimize_samples_each_iteration_with_a_new_key():
    env = gym.make("Pendulum-v1")
    sample_fn, update_fn = pets._init_mpc_optimizer_cem(env.action_space, 3, 8)
    env.close()
    sampling_keys = []

    def recording_sample_fn(mean, var, key):
        sampling_keys.append(np.asarray(jax.random.key_data(key)))
        return sample_fn(mean, var, key)

    config = pets.PETSMPCConfig(
        plan_horizon=3,
        n_particles=2,
        n_samples=8,
        n_opt_iter=4,
        init_with_previous_plan=False,
        reward_model=pendulum_reward,
        action_space_shape=(1,),
        avg_act=jnp.zeros(1),
        init_var=jnp.ones((3, 1)),
        sample_fn=recording_sample_fn,
        update_fn=update_fn,
    )
    model = GaussianMLPEnsemble(5, True, 4, 3, [8], "swish", nnx.Rngs(0))

    pets._pets_optimize(
        config, model, jnp.zeros((3, 1)), jax.random.key(0), jnp.zeros(3)
    )

    assert len(sampling_keys) == 4
    assert len({key.tobytes() for key in sampling_keys}) == 4


@pytest.mark.parametrize(
    ("n_particles", "particles_per_model"),
    [(10, [2, 2, 2, 2, 2]), (7, [2, 2, 1, 1, 1])],
)
def test_pets_optimize_assigns_the_same_balanced_base_models(
    monkeypatch, n_particles, particles_per_model
):
    model_indices = []

    def recording_ts_inf(key, model_idx, acts, obs, dynamics_model):
        model_indices.append(np.asarray(model_idx))
        return ts_inf(key, model_idx, acts, obs, dynamics_model)

    monkeypatch.setattr(pets, "ts_inf", recording_ts_inf)
    env = gym.make("Pendulum-v1")
    sample_fn, update_fn = pets._init_mpc_optimizer_cem(env.action_space, 3, 8)
    env.close()
    config = pets.PETSMPCConfig(
        plan_horizon=3,
        n_particles=n_particles,
        n_samples=8,
        n_opt_iter=2,
        init_with_previous_plan=False,
        reward_model=pendulum_reward,
        action_space_shape=(1,),
        avg_act=jnp.zeros(1),
        init_var=jnp.ones((3, 1)),
        sample_fn=sample_fn,
        update_fn=update_fn,
    )
    model = GaussianMLPEnsemble(5, True, 4, 3, [8], "swish", nnx.Rngs(0))

    for seed in range(3):
        pets._pets_optimize(
            config, model, jnp.zeros((3, 1)), jax.random.key(seed), jnp.zeros(3)
        )

    assert len(model_indices) == 6
    for indices in model_indices:
        np.testing.assert_array_equal(indices, model_indices[0])
    np.testing.assert_array_equal(
        np.bincount(model_indices[0], minlength=5), particles_per_model
    )


def test_train_pets_plans_and_trains_with_different_keys(monkeypatch):
    planning_keys = []
    training_keys = []
    mpc_action = pets.mpc_action
    update_dynamics_model = pets.update_dynamics_model

    def recording_mpc_action(config, state, optimize_fn, obs):
        def recording_optimize_fn(model, plan, key, obs):
            planning_keys.append(np.asarray(jax.random.key_data(key)).tobytes())
            return optimize_fn(model, plan, key, obs)

        return mpc_action(config, state, recording_optimize_fn, obs)

    def recording_update_dynamics_model(
        dynamics_model, observations, actions, next_observations, key, n_epochs
    ):
        training_keys.append(np.asarray(jax.random.key_data(key)).tobytes())
        return update_dynamics_model(
            dynamics_model,
            observations,
            actions,
            next_observations,
            key,
            n_epochs,
        )

    monkeypatch.setattr(pets, "mpc_action", recording_mpc_action)
    monkeypatch.setattr(
        pets, "update_dynamics_model", recording_update_dynamics_model
    )
    env = gym.make("Pendulum-v1")
    dynamics_model = create_pets_state(env, seed=0, hidden_nodes=(8,))

    train_pets(
        env,
        pendulum_reward,
        dynamics_model,
        plan_horizon=2,
        n_particles=2,
        n_samples=4,
        n_opt_iter=1,
        seed=0,
        buffer_size=100,
        total_timesteps=30,
        learning_starts=10,
        learning_starts_gradient_steps=1,
        n_steps_per_iteration=10,
        gradient_steps=1,
        progress_bar=False,
    )
    env.close()

    assert len(planning_keys) == 20
    assert len(training_keys) == 2
    assert not set(planning_keys) & set(training_keys)


def test_train_pets_trains_on_all_transitions(monkeypatch):
    training_sets = []
    update_dynamics_model = pets.update_dynamics_model

    def recording_update_dynamics_model(
        dynamics_model, observations, actions, next_observations, key, n_epochs
    ):
        training_sets.append(
            (
                np.array(observations),
                np.array(actions),
                np.array(next_observations),
            )
        )
        return update_dynamics_model(
            dynamics_model,
            observations,
            actions,
            next_observations,
            key,
            n_epochs,
        )

    monkeypatch.setattr(
        pets, "update_dynamics_model", recording_update_dynamics_model
    )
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
        buffer_size=100,
        total_timesteps=30,
        learning_starts=10,
        learning_starts_gradient_steps=1,
        n_steps_per_iteration=10,
        gradient_steps=1,
        progress_bar=False,
    )
    env.close()

    buffer = result.replay_buffer.buffer
    assert len(training_sets) == 2
    for (observations, actions, next_observations), n_transitions in zip(
        training_sets, (10, 20), strict=True
    ):
        np.testing.assert_array_equal(
            observations, buffer["observation"][:n_transitions]
        )
        np.testing.assert_array_equal(actions, buffer["action"][:n_transitions])
        np.testing.assert_array_equal(
            next_observations, buffer["next_observation"][:n_transitions]
        )


def test_create_pets_state_bootstraps_as_many_samples_as_transitions(
    monkeypatch,
):
    bootstrap_shapes = []
    bootstrap = probabilistic_ensemble.bootstrap

    def recording_bootstrap(*args, **kwargs):
        indices = bootstrap(*args, **kwargs)
        bootstrap_shapes.append(indices.shape)
        return indices

    monkeypatch.setattr(
        probabilistic_ensemble, "bootstrap", recording_bootstrap
    )
    env = gym.make("Pendulum-v1")
    dynamics_model = create_pets_state(env, seed=0, hidden_nodes=(8,))
    env.close()
    observations = jax.random.normal(jax.random.key(1), (20, 3))

    pets.update_dynamics_model(
        dynamics_model,
        observations,
        jax.random.normal(jax.random.key(2), (20, 1)),
        observations + 0.1,
        jax.random.key(3),
        n_epochs=1,
    )

    assert bootstrap_shapes == [(5, 20)]
