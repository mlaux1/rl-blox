import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from numpy.testing import assert_allclose, assert_array_equal

from rl_blox.algorithm.ppo import collect_trajectories, ppo_loss, train_ppo
from rl_blox.algorithm.reinforce import create_policy_gradient_continuous_state
from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.function_approximator.policy_head import SoftmaxPolicy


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


@pytest.mark.parametrize("state_independent_std", [False, True])
def test_ppo_continuous(state_independent_std):
    envs = gym.make_vec(
        "Pendulum-v1",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    state = create_policy_gradient_continuous_state(
        envs,
        policy_state_independent_std=state_independent_std,
        policy_hidden_nodes=[8],
        value_network_hidden_nodes=[8],
        seed=0,
    )
    actor = state.policy

    train_ppo(
        envs,
        actor,
        state.value_function,
        nnx.Optimizer(actor, optax.adam(1e-3), wrt=nnx.Param),
        state.value_function_optimizer,
        iterations=2,
        batch_size=8,
        progress_bar=False,
    )
    envs.close()


def make_ppo_loss_inputs():
    actor = SoftmaxPolicy(MLP(3, 2, [8], "relu", nnx.Rngs(0)))
    rng = np.random.default_rng(0)
    observations = jnp.asarray(rng.normal(size=(5, 3)), jnp.float32)
    actions = jnp.asarray([0, 1, 1, 0, 1])
    logps = actor.log_probability(observations, actions)
    advantages = jnp.asarray(rng.normal(size=5), jnp.float32)
    returns = jnp.asarray(rng.normal(size=5), jnp.float32)
    return actor, logps, observations, actions, advantages, returns


def test_ppo_value_loss_compares_each_value_with_its_return():
    actor, logps, observations, actions, advantages, returns = (
        make_ppo_loss_inputs()
    )
    critic = MLP(3, 1, [8], "relu", nnx.Rngs(1))

    loss = ppo_loss(
        actor, critic, logps, observations, actions, advantages, returns
    )

    # the probability ratios are 1, so the policy loss is -mean(advantages)
    values = critic(observations)[:, 0]
    expected_loss = (
        -jnp.mean(advantages)
        + 0.5 * jnp.mean((returns - values) ** 2)
        - 0.01 * jnp.mean(actor.entropy(observations))
    )
    assert_allclose(loss, expected_loss, rtol=1e-5)


def test_ppo_requires_critic_outputs_with_one_column():
    actor, logps, observations, actions, advantages, returns = (
        make_ppo_loss_inputs()
    )
    mlp = MLP(3, 1, [8], "relu", nnx.Rngs(1))

    with pytest.raises(AssertionError, match="shape"):
        ppo_loss(
            actor,
            lambda observations: mlp(observations)[:, 0],
            logps,
            observations,
            actions,
            advantages,
            returns,
        )


class _ZeroActor:
    def sample(self, obs, key):
        return jnp.zeros((obs.shape[0], 1))


def _critic(obs):
    # value depends on the observation, so a wrong bootstrap is visible
    obs = jnp.asarray(obs)
    return 10.0 * obs[:, :1] + obs[:, 1:2] + 3.0 * obs[:, 2:3]


class _ActionRewardEnv(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, np.float32), {}

    def step(self, action):
        # the reward is the action that the environment receives
        return np.zeros(1, np.float32), float(action[0]), False, False, {}


class _ConstantActor:
    def sample(self, obs, key):
        return jnp.array([[3.0], [-0.5]])


def test_collect_trajectories_clips_actions_to_the_bounds():
    envs = gym.vector.SyncVectorEnv(
        [_ActionRewardEnv, _ActionRewardEnv],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs, _ = envs.reset(seed=0)
    traj = collect_trajectories(
        envs,
        _ConstantActor(),
        lambda obs: jnp.zeros((len(obs), 1)),
        jax.random.key(0),
        batch_size=2,
        last_observation=obs,
    )
    envs.close()

    assert_array_equal(traj.reward, [[1.0, -0.5], [1.0, -0.5]])
    assert_array_equal(traj.action[..., 0], [[3.0, -0.5], [3.0, -0.5]])


def test_collect_trajectories_episode_ends():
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

    # layout (n_steps, n_envs), flags as the environments give them
    assert traj.reward.shape == (5, 2)
    assert_array_equal(traj.truncated, [[0, 0], [0, 0], [1, 1], [0, 0], [0, 0]])
    assert not np.asarray(traj.terminated).any()

    # the value at the truncation is the one of the final observation, not of
    # the first observation of the next episode (stored at index 3)
    observation = np.asarray(traj.observation)
    next_value = np.asarray(traj.next_value)
    first_obs_of_next_episode = observation[3]
    assert not np.allclose(
        next_value[2], np.asarray(_critic(first_obs_of_next_episode))[:, 0]
    )
    # within an episode, the next value is the value of the next observation
    assert_allclose(
        next_value[0], np.asarray(_critic(observation[1]))[:, 0], rtol=1e-5
    )
