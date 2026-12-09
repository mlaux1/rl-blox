import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from numpy.testing import assert_allclose, assert_array_equal

from rl_blox.algorithm.ppo import collect_trajectories, train_ppo
from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.function_approximator.policy_head import SoftmaxPolicy
from rl_blox.blox.gae import compute_gae


def test_ppo(cart_pole_envs):
    seed = 42

    features = cart_pole_envs.observation_space.shape[1]
    actions = int(cart_pole_envs.single_action_space.n)

    actor = MLP(
        features,
        actions,
        [10],
        "relu",
        nnx.Rngs(seed),
    )
    actor = SoftmaxPolicy(actor)

    critic = MLP(
        features,
        1,
        [10],
        "relu",
        nnx.Rngs(seed),
    )

    optimizer_actor = nnx.Optimizer(actor, optax.rprop(0.0003), wrt=nnx.Param)
    optimizer_critic = nnx.Optimizer(critic, optax.rprop(0.0003), wrt=nnx.Param)

    actor, critic, optimizer_actor, optimizer_critic = train_ppo(
        cart_pole_envs,
        actor,
        critic,
        optimizer_actor,
        optimizer_critic,
        iterations=5,
    )


class _ZeroActor:
    def sample(self, obs, key):
        return jnp.zeros((obs.shape[0], 1))


def _critic(obs):
    # value depends on the observation, so a wrong bootstrap is visible
    obs = jnp.asarray(obs)
    return 10.0 * obs[:, :1] + obs[:, 1:2] + 3.0 * obs[:, 2:3]


def test_collect_trajectories_episode_and_segment_ends():
    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
        max_episode_steps=3,
    )
    obs, _ = envs.reset(seed=0)
    traj = collect_trajectories(
        envs,
        _ZeroActor(),
        _critic,
        jax.random.key(0),
        batch_size=5,
        last_observation=obs,
    )
    envs.close()

    n_steps = 5
    done = np.asarray(traj.done).reshape(2, n_steps)
    terminated = np.asarray(traj.terminated).reshape(2, n_steps)
    # truncation after 3 steps and end of each env's segment
    assert_array_equal(done, [[0, 0, 1, 0, 1], [0, 0, 1, 0, 1]])
    assert not terminated.any()

    # the value at the truncation is the one of the final observation, not of
    # the first observation of the next episode (stored at index 3)
    observation = np.asarray(traj.observation).reshape(2, n_steps, 3)
    next_value = np.asarray(traj.next_value).reshape(2, n_steps)
    first_obs_of_next_episode = observation[:, 3]
    assert not np.allclose(
        next_value[:, 2], np.asarray(_critic(first_obs_of_next_episode))[:, 0]
    )
    # within an episode, the next value is the value of the next observation
    assert_allclose(
        next_value[:, 0],
        np.asarray(_critic(observation[:, 1]))[:, 0],
        rtol=1e-5,
    )


def test_gae_does_not_leak_between_environments():
    # flattened env-major layout as produced by collect_trajectories
    rewards = jnp.array([0.0, 0.0, 100.0, 100.0])
    values = jnp.zeros(4)
    next_values = jnp.zeros(4)
    terminated = jnp.zeros(4)
    done = jnp.array([0.0, 1.0, 0.0, 1.0])  # segment ends of env 0 and 1
    advantages, _ = compute_gae(
        rewards, values, next_values, terminated, dones=done
    )
    assert_allclose(advantages[:2], [0.0, 0.0])
