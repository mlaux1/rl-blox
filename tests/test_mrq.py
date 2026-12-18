import numpy as np
import optax
from numpy.testing import assert_allclose

from rl_blox.algorithm import mrq
from rl_blox.algorithm.mrq import (
    create_mrq_state,
    mrq_loss,
    mrq_policy_loss,
    mrq_value,
    train_mrq,
)
from rl_blox.blox.embedding.model_based_encoder import (
    policy_with_encoder_value,
)
from rl_blox.blox.replay_buffer import SubtrajectoryReplayBufferPER


def test_td7(pendulum_env):
    seed = 0
    state = create_mrq_state(pendulum_env, seed=seed)
    train_mrq(
        pendulum_env,
        state.policy_with_encoder,
        state.encoder_optimizer,
        state.policy_optimizer,
        state.q,
        state.q_optimizer,
        state.the_bins,
        total_timesteps=10,
        seed=seed,
    )


def test_mrq_value_has_units_of_rewards(pendulum_env):
    state = create_mrq_state(
        pendulum_env,
        policy_hidden_nodes=[8],
        q_hidden_nodes=[8],
        encoder_zs_dim=8,
        encoder_za_dim=8,
        encoder_zsa_dim=8,
        encoder_hidden_nodes=[8],
    )
    replay_buffer = SubtrajectoryReplayBufferPER(10, horizon=1)
    observation = np.random.default_rng(0).normal(size=(3, 3))
    scaled_value = policy_with_encoder_value(
        state.q, state.policy_with_encoder, observation
    )

    # Reward scale 1 while the buffer is empty, as in train_mrq
    value = mrq_value(
        state.q, state.policy_with_encoder, replay_buffer, observation
    )
    assert_allclose(value, scaled_value)

    for reward in [-2.0, 4.0]:
        replay_buffer.add_sample(
            observation=np.zeros(3),
            action=np.zeros(1),
            reward=reward,
            next_observation=np.zeros(3),
            terminated=False,
            truncated=False,
        )
    value = mrq_value(
        state.q, state.policy_with_encoder, replay_buffer, observation
    )
    assert_allclose(value, 3.0 * scaled_value, rtol=1e-6)


def test_mrq_policy_maximizes_mean_of_both_q_networks(pendulum_env):
    state = create_mrq_state(pendulum_env, seed=0)
    policy = state.policy_with_encoder.policy
    encoder = state.policy_with_encoder.encoder
    observation = np.random.default_rng(0).normal(size=(5, 3))
    zs = encoder.encode_zs(observation)
    activation_weight = 0.1

    activation = policy.policy_net(zs)
    zsa = encoder.encode_zsa(zs, policy.scale_output(activation))
    q1 = state.q.q1(zsa)
    q2 = state.q.q2(zsa)
    # the test can only tell the mean from the minimum if the heads differ
    assert np.all(q1 != q2)

    policy_loss, (dpg_loss, regularization) = mrq_policy_loss(
        policy, state.q, encoder, zs, activation_weight
    )
    assert_allclose(dpg_loss, -(0.5 * (q1 + q2)).mean(), rtol=1e-6)
    assert_allclose(regularization, np.square(activation).mean(), rtol=1e-6)
    assert_allclose(
        policy_loss, dpg_loss + activation_weight * regularization, rtol=1e-6
    )


def test_mrq_value_loss_averages_both_q_networks(pendulum_env):
    state = create_mrq_state(pendulum_env, seed=0)
    encoder = state.policy_with_encoder.encoder
    rng = np.random.default_rng(0)
    observation = rng.normal(size=(8, 3))
    action = rng.uniform(-2.0, 2.0, size=(8, 1))
    reward = 3.0 * rng.normal(size=(8, 1))
    terminated = np.zeros((8, 1))
    batch = (observation, action, reward, observation, terminated, terminated)

    # without bootstrapping, the target is the reward
    value_loss, _ = mrq_loss(
        state.q,
        state.q,
        encoder,
        encoder,
        action,
        batch,
        gamma=0.99,
        reward_scale=1.0,
        target_reward_scale=0.0,
    )

    zsa = encoder.encode_zsa(encoder.encode_zs(observation), action)
    q = np.stack((state.q.q1(zsa).squeeze(), state.q.q2(zsa).squeeze()))
    expected = optax.huber_loss(q, reward[:, 0], delta=1.0).mean()
    assert_allclose(value_loss, expected, rtol=1e-6)


def _small_mrq_state(env, seed=0):
    return create_mrq_state(
        env,
        policy_hidden_nodes=[8],
        q_hidden_nodes=[8],
        encoder_zs_dim=8,
        encoder_za_dim=8,
        encoder_zsa_dim=8,
        encoder_hidden_nodes=[8],
        seed=seed,
    )


def test_mrq_trains_encoder_before_value_updates(pendulum_env, monkeypatch):
    updates = []
    for name, label in [
        ("update_model_based_encoder", "encoder"),
        ("update_critic_and_policy", "value"),
    ]:
        original = getattr(mrq, name)

        def spy(*args, original=original, label=label, **kwargs):
            updates.append(label)
            return original(*args, **kwargs)

        monkeypatch.setattr(mrq, name, spy)

    state = _small_mrq_state(pendulum_env)
    train_mrq(
        pendulum_env,
        state.policy_with_encoder,
        state.encoder_optimizer,
        state.policy_optimizer,
        state.q,
        state.q_optimizer,
        state.the_bins,
        learning_starts=22,
        total_timesteps=33,
        target_delay=5,
        batch_size=8,
        seed=0,
        progress_bar=False,
    )

    # each block of target_delay value updates starts with the encoder updates
    block = ["encoder"] + ["value"] * 5
    assert updates == block + block + ["encoder", "value"]


def test_mrq_keeps_reward_scales_across_calls(pendulum_env, monkeypatch):
    scales = []
    original = mrq.update_critic_and_policy

    def spy(*args, **kwargs):
        scales.append(args[-2:])
        return original(*args, **kwargs)

    monkeypatch.setattr(mrq, "update_critic_and_policy", spy)

    state = _small_mrq_state(pendulum_env)
    kwargs = dict(
        learning_starts=20,
        target_delay=5,
        batch_size=8,
        seed=0,
        progress_bar=False,
    )
    result = train_mrq(
        pendulum_env,
        state.policy_with_encoder,
        state.encoder_optimizer,
        state.policy_optimizer,
        state.q,
        state.q_optimizer,
        state.the_bins,
        total_timesteps=33,
        **kwargs,
    )
    # the second call starts within the block of updates from step 30
    result2 = train_mrq(
        pendulum_env,
        result.policy_with_encoder,
        result.encoder_optimizer,
        result.policy_optimizer,
        result.q,
        result.q_optimizer,
        state.the_bins,
        total_timesteps=35,
        replay_buffer=result.replay_buffer,
        policy_with_encoder_target=result.policy_with_encoder_target,
        q_target=result.q_target,
        reward_scales=result.reward_scales,
        global_step=result.global_step,
        **kwargs,
    )

    assert result2.reward_scales is result.reward_scales
    assert len(scales) == 15
    assert scales[11:] == [scales[10]] * 4
