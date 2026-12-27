from functools import partial
from operator import attrgetter

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
from flax import nnx

from rl_blox.algorithm.ddpg import create_ddpg_state, train_ddpg
from rl_blox.algorithm.mrq import (
    RewardScales,
    create_mrq_state,
    train_mrq,
)
from rl_blox.algorithm.sac import EntropyControl, create_sac_state, train_sac
from rl_blox.algorithm.smt import train_smt
from rl_blox.algorithm.td3 import create_td3_state, train_td3
from rl_blox.algorithm.td7 import (
    ValueClippingState,
    create_td7_state,
    train_td7,
)
from rl_blox.blox.checkpointing import CheckpointState
from rl_blox.blox.multitask import DiscreteTaskSet
from rl_blox.blox.replay_buffer import (
    LAP,
    MultiTaskReplayBuffer,
    ReplayBuffer,
    SubtrajectoryReplayBufferPER,
)
from rl_blox.logging.logger import AIMLogger

env_name = "Pendulum-v1"


def make_reset(create_state, state, targets):
    """Create a function that reinitializes the backbone for SMT.

    ``train_st`` holds references to the networks and optimizers, so they
    are reinitialized in place. ``targets`` maps target networks to the
    fields of the state that they are copies of.
    """

    def reset_st(seed):
        fresh = create_state(env, seed=seed)
        for old, new in zip(state, fresh, strict=True):
            if isinstance(old, nnx.Module | nnx.Optimizer):
                nnx.update(old, nnx.state(new))
        for target, field in targets:
            nnx.update(target, nnx.state(getattr(fresh, field)))

    return reset_st


def set_context(env: gym.Env, context):
    env.unwrapped.g = context[0]


base_env = gym.make(env_name)
contexts = np.linspace(0, 20, 21)[:, np.newaxis]

train_set = DiscreteTaskSet(base_env, set_context, contexts, context_aware=True)
eval_set = DiscreteTaskSet(
    gym.make(env_name), set_context, contexts, context_aware=True
)


seed = 2
verbose = False
# Backbone algorithm to use for SMT: "SAC", "DDPG", "TD3", "TD7", "MR.Q"
backbone = "SAC"

if verbose:
    print(
        "This example uses the AIM logger. You will not see any output on "
        "stdout. Run 'aim up' to analyze the progress."
    )
logger = AIMLogger()
logger.define_experiment(
    env_name="Pendulum-v1",
    algorithm_name=f"SMT-{backbone}",
    hparams={},
)

env = train_set.get_task(0)
# Policy that SMT evaluates to select tasks
get_policy = attrgetter("policy")
if backbone == "DDPG":
    state = create_ddpg_state(env, seed=seed)
    policy_target = nnx.clone(state.policy)
    q_target = nnx.clone(state.q)
    replay_buffer = MultiTaskReplayBuffer(
        ReplayBuffer(buffer_size=100_000),
        len(train_set),
    )

    train_st = partial(
        train_ddpg,
        policy=state.policy,
        policy_optimizer=state.policy_optimizer,
        q=state.q,
        q_optimizer=state.q_optimizer,
        policy_target=policy_target,
        q_target=q_target,
        learning_starts=1_000,
    )
    reset_st = make_reset(
        create_ddpg_state,
        state,
        [(policy_target, "policy"), (q_target, "q")],
    )
elif backbone == "TD3":
    state = create_td3_state(env, seed=seed)
    q_target = nnx.clone(state.q)
    policy_target = nnx.clone(state.policy)
    replay_buffer = MultiTaskReplayBuffer(
        ReplayBuffer(buffer_size=100_000),
        len(train_set),
    )

    train_st = partial(
        train_td3,
        policy=state.policy,
        policy_optimizer=state.policy_optimizer,
        q=state.q,
        q_optimizer=state.q_optimizer,
        q_target=q_target,
        policy_target=policy_target,
        learning_starts=1_000,
    )
    reset_st = make_reset(
        create_td3_state,
        state,
        [(policy_target, "policy"), (q_target, "q")],
    )
elif backbone == "TD7":
    state = create_td7_state(env, seed=seed)
    actor_target = nnx.clone(state.actor)
    critic_target = nnx.clone(state.critic)
    fixed_embedding = nnx.clone(state.embedding)
    fixed_embedding_target = nnx.clone(state.embedding)
    value_clipping_state = ValueClippingState()
    checkpoint_state = CheckpointState()
    replay_buffer = MultiTaskReplayBuffer(
        LAP(buffer_size=100_000),
        len(train_set),
    )

    train_st = partial(
        train_td7,
        embedding=state.embedding,
        embedding_optimizer=state.embedding_optimizer,
        actor=state.actor,
        actor_optimizer=state.actor_optimizer,
        critic=state.critic,
        critic_optimizer=state.critic_optimizer,
        critic_target=critic_target,
        actor_target=actor_target,
        fixed_embedding=fixed_embedding,
        fixed_embedding_target=fixed_embedding_target,
        value_clipping_state=value_clipping_state,
        checkpoint_state=checkpoint_state,
        use_checkpoints=False,
        learning_starts=1_000,
    )
    reset_networks = make_reset(
        create_td7_state,
        state,
        [
            (actor_target, "actor"),
            (critic_target, "critic"),
            (fixed_embedding, "embedding"),
            (fixed_embedding_target, "embedding"),
        ],
    )

    def reset_td7(seed):
        reset_networks(seed)
        value_clipping_state.__init__()
        checkpoint_state.__init__()

    reset_st = reset_td7
elif backbone == "MR.Q":
    state = create_mrq_state(env, seed=seed)
    q_target = nnx.clone(state.q)
    policy_with_encoder_target = nnx.clone(state.policy_with_encoder)
    replay_buffer = MultiTaskReplayBuffer(
        SubtrajectoryReplayBufferPER(buffer_size=100_000, horizon=5),
        len(train_set),
    )

    train_st = partial(
        train_mrq,
        policy_with_encoder=state.policy_with_encoder,
        encoder_optimizer=state.encoder_optimizer,
        policy_optimizer=state.policy_optimizer,
        q=state.q,
        q_optimizer=state.q_optimizer,
        the_bins=state.the_bins,
        q_target=q_target,
        policy_with_encoder_target=policy_with_encoder_target,
        reward_scales=RewardScales(),
        learning_starts=1_000,
    )
    get_policy = attrgetter("policy_with_encoder")
    reset_st = make_reset(
        create_mrq_state,
        state,
        [
            (q_target, "q"),
            (policy_with_encoder_target, "policy_with_encoder"),
        ],
    )
else:
    assert backbone == "SAC", "Backbone must be either 'DDPG' or 'SAC'."
    state = create_sac_state(env, seed=seed)
    q_target = nnx.clone(state.q)
    entroy_control = EntropyControl(env, 0.2, True, 1e-3)
    replay_buffer = MultiTaskReplayBuffer(
        ReplayBuffer(buffer_size=100_000),
        len(train_set),
    )

    train_st = partial(
        train_sac,
        policy=state.policy,
        policy_optimizer=state.policy_optimizer,
        q=state.q,
        q_optimizer=state.q_optimizer,
        q_target=q_target,
        entropy_control=entroy_control,
        learning_starts=1_000,
    )
    reset_networks = make_reset(create_sac_state, state, [(q_target, "q")])

    def reset_sac(seed):
        reset_networks(seed)
        # EntropyControl is not an nnx module, so it is reinitialized in place
        entroy_control.__init__(env, 0.2, True, 1e-3)

    reset_st = reset_sac

result = train_smt(
    train_set,
    eval_set,
    train_st,
    total_timesteps=20_000,
    b1_fraction=0.55,
    solved_threshold=-100.0,
    unsolvable_threshold=-1000.0,
    # One evaluation (21 tasks x 200 steps) after 3000 steps, so that the
    # remaining refills are based on it
    eval_freq=3_000,
    n_eval_episodes=1,
    get_policy=get_policy,
    reset_st=reset_st,
    replay_buffer=replay_buffer,
    logger=logger,
    seed=seed,
)

# Evaluation
result_st = result.result
if backbone == "MR.Q":
    policy = result_st.policy_with_encoder
else:
    policy = result_st.policy

base_env = gym.make(env_name, render_mode="human")
test_set = DiscreteTaskSet(base_env, set_context, contexts, context_aware=True)

for task_id in range(len(test_set)):
    print(f"Evaluating task {task_id}")
    env = test_set.get_task(task_id)
    done = False
    infos = {}
    obs, _ = env.reset()
    while not done:
        if backbone == "SAC":
            action = np.asarray(policy(jnp.asarray(obs))[0])
        else:
            action = np.asarray(policy(jnp.asarray(obs)))
        next_obs, reward, termination, truncation, infos = env.step(action)
        done = termination or truncation
        if verbose:
            if backbone == "MR.Q":
                zsa = policy.encoder.encode_zsa(
                    policy.encoder.encode_zs(jnp.asarray(obs)),
                    jnp.asarray(action),
                )
                q_value = result_st.q(zsa)
            elif backbone == "TD7":
                zsa, zs = result_st.fixed_embedding(
                    jnp.asarray(obs),
                    jnp.asarray(action),
                )
                q_value = result_st.critic(
                    jnp.concatenate((obs, action)), zsa=zsa, zs=zs
                )
            else:
                q_value = result_st.q(jnp.concatenate((obs, action)))
            print(f"{q_value=}")
        obs = np.asarray(next_obs)
