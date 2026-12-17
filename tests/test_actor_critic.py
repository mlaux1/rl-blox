import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from rl_blox.algorithm.actor_critic import (
    actor_critic_policy_gradient,
    train_ac,
)
from rl_blox.algorithm.reinforce import create_policy_gradient_continuous_state
from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.function_approximator.policy_head import SoftmaxPolicy


def test_actor_critic(inverted_pendulum_env):
    ac_state = create_policy_gradient_continuous_state(
        inverted_pendulum_env,
        policy_shared_head=True,
        policy_hidden_nodes=[32, 32],
        policy_learning_rate=3e-4,
        value_network_hidden_nodes=[128, 128],
        value_network_learning_rate=1e-2,
        seed=42,
    )

    train_ac(
        inverted_pendulum_env,
        ac_state.policy,
        ac_state.policy_optimizer,
        ac_state.value_function,
        ac_state.value_function_optimizer,
        seed=42,
        total_timesteps=10,
    )


def test_actor_critic_requires_one_value_per_sample():
    policy = SoftmaxPolicy(MLP(3, 2, [8], "relu", nnx.Rngs(0)))
    value_function = MLP(3, 1, [8], "relu", nnx.Rngs(1))
    observations = jax.random.normal(jax.random.key(0), (4, 3))

    with pytest.raises(AssertionError, match="shape"):
        actor_critic_policy_gradient(
            policy,
            lambda o: value_function(o)[:, 0],
            observations,
            jnp.array([0, 1, 1, 0]),
            observations,
            jnp.ones(4),
            jnp.ones(4),
            0.9,
        )
