import jax
import optax
from flax import nnx
from numpy.testing import assert_array_equal

from rl_blox.algorithm import td3
from rl_blox.algorithm.td3 import create_td3_state, train_td3


def test_td3(inverted_pendulum_env):
    td3_state = create_td3_state(
        inverted_pendulum_env,
        policy_hidden_nodes=[32, 32],
        policy_learning_rate=3e-4,
        q_hidden_nodes=[128, 128],
        q_learning_rate=1e-2,
        seed=42,
    )

    train_td3(
        inverted_pendulum_env,
        td3_state.policy,
        td3_state.policy_optimizer,
        td3_state.q,
        td3_state.q_optimizer,
        total_timesteps=10,
    )


def test_td3_uses_separate_target_policy_noise(pendulum_env, monkeypatch):
    noise = {}

    def spy(name, make_sampler):
        def wrapped(action_space, noise_scale, *args):
            noise[name] = noise_scale
            return make_sampler(action_space, noise_scale, *args)

        return wrapped

    monkeypatch.setattr(
        td3, "make_sample_actions", spy("exploration", td3.make_sample_actions)
    )
    monkeypatch.setattr(
        td3,
        "make_sample_target_actions",
        spy("target", td3.make_sample_target_actions),
    )

    state = create_td3_state(pendulum_env, seed=0)
    train_td3(
        pendulum_env,
        state.policy,
        state.policy_optimizer,
        state.q,
        state.q_optimizer,
        exploration_noise=0.05,
        target_policy_noise=0.3,
        total_timesteps=5,
        learning_starts=2,
        batch_size=2,
        progress_bar=False,
    )
    assert noise == {"exploration": 0.05, "target": 0.3}


def test_td3_actor_maximizes_q1(pendulum_env):
    def train(q2_seed):
        # create the donor of q2 first: create_td3_state seeds the action space
        q2 = create_td3_state(pendulum_env, seed=q2_seed).q.q2
        state = create_td3_state(pendulum_env, seed=0)
        state.q.q2 = q2
        # with frozen critics, only the actor update can depend on q2
        q_optimizer = nnx.Optimizer(state.q, optax.sgd(0.0), wrt=nnx.Param)
        result = train_td3(
            pendulum_env,
            state.policy,
            state.policy_optimizer,
            state.q,
            q_optimizer,
            policy_delay=1,
            total_timesteps=30,
            learning_starts=10,
            batch_size=8,
            seed=0,
            progress_bar=False,
        )
        return jax.tree.leaves(nnx.state(result.policy, nnx.Param))

    for a, b in zip(train(1), train(2), strict=True):
        assert_array_equal(a, b)
