import gymnasium as gym
import pytest

from rl_blox.algorithm import td7
from rl_blox.algorithm.td7 import create_td7_state, train_td7
from rl_blox.blox.checkpointing import CheckpointState
from rl_blox.logging.logger import MemoryLogger


def test_td7(pendulum_env):
    seed = 0
    td7_state = create_td7_state(pendulum_env, seed=seed)
    train_td7(
        pendulum_env,
        embedding=td7_state.embedding,
        embedding_optimizer=td7_state.embedding_optimizer,
        actor=td7_state.actor,
        actor_optimizer=td7_state.actor_optimizer,
        critic=td7_state.critic,
        critic_optimizer=td7_state.critic_optimizer,
        total_timesteps=10,
        seed=seed,
    )


def test_default_sale_encoders_have_two_hidden_layers(pendulum_env):
    embedding = create_td7_state(pendulum_env, seed=0).embedding
    n_observations = pendulum_env.observation_space.shape[0]
    n_actions = pendulum_env.action_space.shape[0]

    for encoder, n_inputs in [
        (embedding._state_embedding, n_observations),
        (embedding.state_action_embedding, 256 + n_actions),
    ]:
        layers = [*encoder.hidden_layers, encoder.output_layer]
        assert [layer.kernel.shape for layer in layers] == [
            (n_inputs, 256),
            (256, 256),
            (256, 256),
        ]


def _batches_of_training_steps(env, episode_length, **kwargs):
    """Train TD7 and return the last step and size of each training batch."""
    env = gym.wrappers.TimeLimit(env, episode_length)
    td7_state = create_td7_state(env, seed=0)
    logger = MemoryLogger()
    train_td7(
        env,
        embedding=td7_state.embedding,
        embedding_optimizer=td7_state.embedding_optimizer,
        actor=td7_state.actor,
        actor_optimizer=td7_state.actor_optimizer,
        critic=td7_state.critic,
        critic_optimizer=td7_state.critic_optimizer,
        seed=0,
        batch_size=8,
        logger=logger,
        progress_bar=False,
        **kwargs,
    )
    steps, sizes = logger.get_stat("training steps", x_key="step")
    return list(zip(steps, sizes, strict=True))


@pytest.mark.parametrize("pass_new_state", [True, False])
def test_start_with_maximum_number_of_assessment_episodes(
    pendulum_env, pass_new_state
):
    batches = _batches_of_training_steps(
        pendulum_env,
        episode_length=10,
        total_timesteps=30,
        learning_starts=0,
        max_episodes_when_checkpointing=3,
        steps_before_checkpointing=0,
        checkpoint_state=CheckpointState() if pass_new_state else None,
    )
    assert batches == [(30, 30)]


@pytest.mark.parametrize("learning_starts,first_batch", [(10, 20), (11, 30)])
def test_do_not_assess_episode_with_random_steps(
    pendulum_env, learning_starts, first_batch
):
    batches = _batches_of_training_steps(
        pendulum_env,
        episode_length=10,
        total_timesteps=30,
        learning_starts=learning_starts,
    )
    assert batches[0] == (first_batch, 10)


def _small_td7_state(env):
    return create_td7_state(
        env,
        n_embedding_dimensions=8,
        state_embedding_hidden_nodes=[8],
        state_action_embedding_hidden_nodes=[8],
        policy_sa_encoding_nodes=8,
        policy_hidden_nodes=[8],
        q_sa_encoding_nodes=8,
        q_hidden_nodes=[8],
        seed=0,
    )


@pytest.mark.parametrize("use_checkpoints", [True, False])
def test_continue_training_from_result(
    pendulum_env, monkeypatch, use_checkpoints
):
    epochs = []
    clipping_ranges = []
    original = td7._train_step

    def spy(*args):
        value_clipping_state, epoch = args[9], args[11]
        epochs.append(epoch)
        clipping_ranges.append(
            (
                value_clipping_state.min_target_value,
                value_clipping_state.max_target_value,
            )
        )
        return original(*args)

    monkeypatch.setattr(td7, "_train_step", spy)

    env = gym.wrappers.TimeLimit(pendulum_env, 10)
    state = _small_td7_state(env)._asdict()
    n_epochs = []
    for episode in range(1, 5):
        result = train_td7(
            env,
            **state,
            seed=episode,
            total_timesteps=10 * episode,
            learning_starts=0,
            target_delay=5,
            use_checkpoints=use_checkpoints,
            max_episodes_when_checkpointing=2,
            steps_before_checkpointing=0,
            batch_size=8,
            progress_bar=False,
        )
        n_epochs.append(len(epochs))
        for name, value in state.items():
            if name != "global_step":
                assert value is getattr(result, name), name
        state = result._asdict()
        state.pop("policy")

    # The first checkpoint is always assessed with two episodes, i.e., calls.
    assert n_epochs[:2] == ([0, 20] if use_checkpoints else [10, 20])
    assert epochs == list(range(1, n_epochs[-1] + 1))
    assert clipping_ranges[:5] == [(0.0, 0.0)] * 5
    assert (0.0, 0.0) not in clipping_ranges[5:]


def test_result_contains_policy_for_evaluation(pendulum_env):
    kwargs = dict(
        total_timesteps=20,
        learning_starts=0,
        batch_size=8,
        progress_bar=False,
    )
    env = gym.wrappers.TimeLimit(pendulum_env, 10)

    state = _small_td7_state(env)
    result = train_td7(env, *state, use_checkpoints=True, **kwargs)
    assert result.policy is result.checkpoint
    assert result.actor is state.actor
    assert result.policy.actor is not result.actor
    assert result.policy.embedding is not result.fixed_embedding

    state = _small_td7_state(env)
    result = train_td7(env, *state, use_checkpoints=False, **kwargs)
    assert result.checkpoint is None
    assert result.policy.actor is result.actor is state.actor
    assert result.policy.embedding is result.fixed_embedding
