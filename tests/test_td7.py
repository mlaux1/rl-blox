import gymnasium as gym
import pytest

from rl_blox.algorithm.td7 import create_td7_state, train_td7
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


def test_start_with_maximum_number_of_assessment_episodes(pendulum_env):
    batches = _batches_of_training_steps(
        pendulum_env,
        episode_length=10,
        total_timesteps=30,
        learning_starts=0,
        max_episodes_when_checkpointing=3,
        steps_before_checkpointing=0,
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
