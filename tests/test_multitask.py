import warnings
from functools import partial

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from gymnasium.envs.classic_control.pendulum import PendulumEnv
from gymnasium.vector import SyncVectorEnv
from numpy.testing import assert_array_equal

from rl_blox.algorithm.ddqn import train_ddqn
from rl_blox.algorithm.mrq import train_mrq
from rl_blox.algorithm.sac import EntropyControl, create_sac_state, train_sac
from rl_blox.algorithm.td7 import train_td7
from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.multitask import (
    DiscreteTaskSet,
    EvalEpisode,
    RoundRobinSelector,
    evaluate_tasks,
    get_task_env,
    max_evaluation_steps,
    mean_task_scores,
    n_warmup_selections,
    next_evaluation_step,
    prepare_evaluation,
    task_id_observation,
    train_task,
    warn_if_state_not_bound,
)
from rl_blox.blox.replay_buffer import MultiTaskReplayBuffer, ReplayBuffer
from rl_blox.logging.logger import MemoryLogger

EPISODE_LENGTH = 200  # fixed length of Pendulum episodes


def make_train_st(env):
    state = create_sac_state(
        env, policy_hidden_nodes=[8], q_hidden_nodes=[8], seed=0
    )
    # Random actions without updates keep the tests fast
    return partial(
        train_sac,
        policy=state.policy,
        policy_optimizer=state.policy_optimizer,
        q=state.q,
        q_target=nnx.clone(state.q),
        q_optimizer=state.q_optimizer,
        entropy_control=EntropyControl(env, 0.2, False, 1e-3),
        replay_buffer=ReplayBuffer(buffer_size=1_000),
        learning_starts=10_000,
    )


def test_train_task_counts_steps_of_all_episodes():
    env = gym.make("Pendulum-v1")

    _, steps, returns = train_task(
        make_train_st(env),
        env,
        task_id=0,
        n_episodes=2,
        total_timesteps=10_000,
        global_step=100,
        seed=0,
    )

    assert steps == 2 * EPISODE_LENGTH
    assert returns.shape == (2,)


def test_train_task_stops_when_budget_runs_out():
    env = gym.make("Pendulum-v1")

    _, steps, returns = train_task(
        make_train_st(env),
        env,
        task_id=0,
        n_episodes=2,
        total_timesteps=1_300,
        global_step=1_000,
        seed=0,
    )

    assert steps == 300
    assert returns.shape == (1,)


def test_train_task_logs_task_id():
    env = gym.make("Pendulum-v1")
    logger = MemoryLogger()

    train_task(
        make_train_st(env),
        env,
        task_id=3,
        n_episodes=1,
        total_timesteps=10_000,
        global_step=0,
        seed=0,
        logger=logger,
    )

    assert logger.stats["task_id"] == [3]


def test_n_warmup_selections_covers_whole_rounds():
    assert n_warmup_selections(10, 0, 1) == 0
    assert n_warmup_selections(10, 2, 1) == 20
    # At least 3 episodes per task with 2 episodes per selection
    assert n_warmup_selections(10, 3, 2) == 20


def test_train_task_passes_view_of_multitask_replay_buffer():
    env = gym.make("Pendulum-v1")
    replay_buffer = MultiTaskReplayBuffer(ReplayBuffer(buffer_size=1_000), 3)

    train_task(
        make_train_st(env),
        env,
        task_id=2,
        n_episodes=1,
        total_timesteps=10_000,
        global_step=0,
        seed=0,
        replay_buffer=replay_buffer,
    )

    assert [len(buffer) for buffer in replay_buffer.buffers] == [0, 0, 200]


def make_ddqn_train_st(**kwargs):
    q_net = MLP(4, 2, [8], "relu", rngs=nnx.Rngs(0))
    return partial(
        train_ddqn,
        q_net=q_net,
        optimizer=nnx.Optimizer(q_net, optax.adam(1e-3), wrt=nnx.Param),
        **kwargs,
    )


def test_warn_if_state_not_bound_checks_target_networks():
    with pytest.warns(UserWarning, match="q_target_net"):
        warn_if_state_not_bound(
            make_ddqn_train_st(replay_buffer=ReplayBuffer(buffer_size=10))
        )


def test_warn_if_state_not_bound_accepts_replay_buffer_from_scheduler():
    q_net = MLP(4, 2, [8], "relu", rngs=nnx.Rngs(0))
    train_st = make_ddqn_train_st(q_target_net=q_net)

    with pytest.warns(UserWarning, match="replay_buffer"):
        warn_if_state_not_bound(train_st)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_state_not_bound(train_st, replay_buffer_passed=True)


def test_warn_if_state_not_bound_checks_mrq_reward_scales():
    with pytest.warns(UserWarning, match="reward_scales"):
        warn_if_state_not_bound(partial(train_mrq))


def test_warn_if_state_not_bound_checks_td7_state():
    train_st = partial(
        train_td7,
        actor_target=object(),
        critic_target=object(),
        fixed_embedding=object(),
        fixed_embedding_target=object(),
    )

    with pytest.warns(
        UserWarning, match="value_clipping_state, checkpoint, checkpoint_state"
    ):
        warn_if_state_not_bound(train_st, replay_buffer_passed=True)

    train_st = partial(
        train_st, value_clipping_state=object(), use_checkpoints=False
    )
    with pytest.warns(UserWarning, match="^checkpoint_state not bound"):
        warn_if_state_not_bound(train_st, replay_buffer_passed=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_state_not_bound(
            partial(train_st, checkpoint_state=object()),
            replay_buffer_passed=True,
        )


def test_round_robin_selector_starts_with_first_task():
    selector = RoundRobinSelector(np.arange(3))
    selected = []
    for _ in range(4):
        selected.append(int(selector.select()))
        selector.feedback(0.0)

    assert selected == [0, 1, 2, 0]


class ConstantPolicy(nnx.Module):
    def __call__(self, observation):
        return jnp.zeros(1)


def make_eval_set(n_tasks=2, episode_length=5):
    return SyncVectorEnv(
        [
            lambda: gym.make("Pendulum-v1", max_episode_steps=episode_length)
            for _ in range(n_tasks)
        ]
    )


def test_evaluate_tasks_with_deterministic_policy():
    episodes, n_steps, key = evaluate_tasks(
        ConstantPolicy(), make_eval_set(), 3
    )

    assert n_steps == 2 * 3 * 5
    assert key is None
    assert [len(task_episodes) for task_episodes in episodes] == [3, 3]
    episode = episodes[1][0]
    assert episode.task_id == 1
    assert episode.rewards.shape == (5,)
    assert len(episode.infos) == 5
    assert episode.log_probs is None


def test_evaluate_tasks_samples_stochastic_policy():
    env = gym.make("Pendulum-v1")
    policy = create_sac_state(env, policy_hidden_nodes=[8], seed=0).policy
    key = jax.random.key(0)

    episodes, _, new_key = evaluate_tasks(policy, make_eval_set(1), 1, key)

    assert episodes[0][0].log_probs.shape == (5,)
    assert not jnp.array_equal(
        jax.random.key_data(new_key), jax.random.key_data(key)
    )


def test_max_evaluation_steps():
    assert max_evaluation_steps(make_eval_set(), 3, None) == 2 * 3 * 5
    assert max_evaluation_steps(make_eval_set(), 3, 7) == 2 * 3 * 7


def test_prepare_evaluation_seeds_tasks_and_returns_bound():
    eval_sets = [make_eval_set() for _ in range(3)]

    max_eval_steps = [
        prepare_evaluation(eval_set, 2, 10, 3, None, 100, seed)
        for eval_set, seed in zip(eval_sets, [4, 4, 5], strict=True)
    ]

    assert max_eval_steps == [2 * 3 * 5] * 3
    observations = [
        [eval_set.envs[i].reset()[0] for i in range(2)]
        for eval_set in eval_sets
    ]
    assert np.array_equal(observations[0], observations[1])
    assert not np.array_equal(observations[0], observations[2])


@pytest.mark.parametrize(
    "args",
    [
        (2, 0, 3),  # eval_freq
        (2, 10, 0),  # n_eval_episodes
        (3, 10, 3),  # number of tasks
    ],
)
def test_prepare_evaluation_rejects_invalid_arguments(args):
    n_tasks, eval_freq, n_eval_episodes = args
    with pytest.raises(ValueError):
        prepare_evaluation(
            make_eval_set(), n_tasks, eval_freq, n_eval_episodes, None, 100, 0
        )


def test_prepare_evaluation_warns_if_bound_is_unknown():
    eval_set = SyncVectorEnv([PendulumEnv, PendulumEnv])

    with pytest.warns(UserWarning, match="infer the episode length"):
        assert prepare_evaluation(eval_set, 2, 10, 3, None, 100, 0) == 0

    # No evaluation takes place within the budget
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert prepare_evaluation(eval_set, 2, 100, 3, None, 100, 0) == 0
    # The episode length is given
    assert prepare_evaluation(eval_set, 2, 10, 3, 7, 100, 0) == 2 * 3 * 7


def test_mean_task_scores():
    episodes = [
        [EvalEpisode(0, np.ones(2), [{}, {}]), EvalEpisode(0, np.ones(4), [])],
        [EvalEpisode(1, np.zeros(3), [])],
    ]

    scores = mean_task_scores(episodes, lambda e: np.sum(e.rewards))

    assert scores.tolist() == [3.0, 0.0]


def test_next_evaluation_step_skips_due_steps_that_passed():
    assert next_evaluation_step(100, 100, 130) == 200
    # The evaluation took longer than eval_freq
    assert next_evaluation_step(100, 100, 250) == 300
    assert next_evaluation_step(100, 100, 300) == 400


def test_task_id_observation_prepends_task_id():
    env = task_id_observation(gym.make("Pendulum-v1"), 2, 3)
    base_obs, _ = gym.make("Pendulum-v1").reset(seed=0)

    obs, _ = env.reset(seed=0)
    next_obs = env.step(np.zeros(1))[0]

    assert obs.dtype == np.float32
    assert_array_equal(obs, np.concatenate(([2.0], base_obs)))
    assert next_obs[0] == 2.0
    space = env.observation_space
    assert space.shape == (4,)
    assert space.dtype == np.float32
    assert_array_equal(space.low[:2], [0.0, -1.0])
    assert_array_equal(space.high[:2], [2.0, 1.0])
    assert space.contains(obs)


@pytest.mark.parametrize("task_id", [-1, 3])
def test_task_id_observation_rejects_invalid_task_id(task_id):
    with pytest.raises(ValueError, match="Invalid task id"):
        task_id_observation(gym.make("Pendulum-v1"), task_id, 3)


def make_gravity_task_set(**kwargs):
    def set_gravity(env, context):
        env.unwrapped.g = context[0]

    contexts = np.array([[5.0], [10.0], [15.0]])
    return DiscreteTaskSet(
        gym.make("Pendulum-v1"), set_gravity, contexts, **kwargs
    )


@pytest.mark.parametrize(
    "kwargs, first_entries",
    [
        ({"context_aware": True}, [5.0, 10.0, 15.0]),
        ({"context_aware": True, "context": "task_id"}, [0.0, 1.0, 2.0]),
    ],
)
def test_discrete_task_set_prepends_context(kwargs, first_entries):
    task_set = make_gravity_task_set(**kwargs)

    for task_id, first_entry in enumerate(first_entries):
        env = get_task_env(task_set, task_id)
        obs, _ = env.reset(seed=0)

        assert env.unwrapped.g == 5.0 * (task_id + 1)
        assert obs.shape == env.observation_space.shape == (4,)
        assert obs[0] == first_entry


def test_discrete_task_set_rejects_task_id_without_context_aware():
    with pytest.raises(ValueError, match="requires context_aware"):
        make_gravity_task_set(context_aware=False, context="task_id")


def test_discrete_task_set_rejects_unknown_context():
    with pytest.raises(ValueError, match="Unknown context"):
        make_gravity_task_set(context_aware=True, context="index")


def test_task_id_observation_in_vector_task_set():
    task_set = SyncVectorEnv(
        [
            lambda task_id=task_id: task_id_observation(
                gym.make("Pendulum-v1"), task_id, 2
            )
            for task_id in range(2)
        ]
    )

    assert task_set.single_observation_space.shape == (4,)
    assert get_task_env(task_set, 1).reset(seed=0)[0][0] == 1.0


def test_task_id_context_with_multidimensional_observations():
    def set_gravity(env, context):
        env.unwrapped.g = context[0]

    env = gym.wrappers.ReshapeObservation(gym.make("Pendulum-v1"), (3, 1))
    task_set = DiscreteTaskSet(
        env,
        set_gravity,
        np.array([[5.0], [10.0]]),
        context_aware=True,
        context="task_id",
    )

    obs, _ = task_set.get_task(1).reset(seed=0)

    assert obs.shape == (4,)
    assert obs[0] == 1
