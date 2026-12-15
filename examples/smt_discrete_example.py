from functools import partial

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from rl_blox.algorithm.ddqn import train_ddqn
from rl_blox.algorithm.nature_dqn import train_nature_dqn
from rl_blox.algorithm.smt import train_smt
from rl_blox.blox.embedding.task_embedding import (
    create_mlp_with_task_embedding,
    limit_task_embedding_norm,
)
from rl_blox.blox.function_approximator.mlp import MLP
from rl_blox.blox.multitask import DiscreteTaskSet
from rl_blox.blox.replay_buffer import MultiTaskReplayBuffer, ReplayBuffer
from rl_blox.logging.logger import AIMLogger

env_name = "MountainCar-v0"


class GreedyPolicy(nnx.Module):
    """Policy that SMT evaluates: the greedy action of the Q-network."""

    def __init__(self, q_net):
        self.q_net = q_net

    def __call__(self, observation):
        return jnp.argmax(self.q_net(observation))


def set_context(env, context):
    env.unwrapped.goal_velocity = context


seed = 2
verbose = 2
# Backbone algorithm to use for SMT: "DDQN", "NDQN"
backbone = "DDQN"
# Observe the task parameters instead of learning task embeddings
context_in_observation = False
# Task embeddings need the task ID in the observations
context = "parameters" if context_in_observation else "task_id"

base_env = gym.make(env_name)
contexts = np.linspace(0, 0.3, 11)[:, np.newaxis]

train_set = DiscreteTaskSet(
    base_env, set_context, contexts, context_aware=True, context=context
)
eval_set = DiscreteTaskSet(
    gym.make(env_name),
    set_context,
    contexts,
    context_aware=True,
    context=context,
)

if verbose:
    print(
        "This example uses the AIM logger. You will not see any output on "
        "stdout. Run 'aim up' to analyze the progress."
    )
logger = AIMLogger()
logger.define_experiment(
    env_name="MountainCar-v0",
    algorithm_name=f"SMT-{backbone}",
    hparams={},
)

env = train_set.get_task(0)


def create_q_net(seed):
    if context_in_observation:
        return MLP(
            n_features=env.observation_space.shape[0],
            n_outputs=int(env.action_space.n),
            activation="relu",
            hidden_nodes=[128, 128],
            rngs=nnx.Rngs(seed),
        )
    else:
        return create_mlp_with_task_embedding(
            n_tasks=len(train_set),
            task_embedding_dim=10,
            n_features=env.observation_space.shape[0],
            n_outputs=int(env.action_space.n),
            activation="relu",
            hidden_nodes=[128, 128],
            rngs=nnx.Rngs(seed),
        )


def create_optimizer(q_net):
    tx = optax.adam(0.003)
    if not context_in_observation:
        tx = optax.chain(
            tx, limit_task_embedding_norm(q_net.layers[0].max_norm)
        )
    return nnx.Optimizer(q_net, tx, wrt=nnx.Param)


q_net = create_q_net(seed)
q_target_net = nnx.clone(q_net)
replay_buffer = MultiTaskReplayBuffer(
    ReplayBuffer(buffer_size=100_000, discrete_actions=True),
    len(train_set),
)
optimizer = create_optimizer(q_net)


def reset_st(seed):
    """Reinitialize the Q-network, including task embeddings, for SMT.

    ``train_st`` holds references to the network, its target, and the
    optimizer, so they are reinitialized in place.
    """
    fresh_q_net = create_q_net(seed)
    nnx.update(q_net, nnx.state(fresh_q_net))
    nnx.update(q_target_net, nnx.state(fresh_q_net))
    nnx.update(optimizer, nnx.state(create_optimizer(fresh_q_net)))


if backbone == "DDQN":
    train_st = partial(
        train_ddqn,
        q_net=q_net,
        optimizer=optimizer,
        q_target_net=q_target_net,
        huber_delta=10.0,
    )
elif backbone == "NDQN":
    train_st = partial(
        train_nature_dqn,
        q_net=q_net,
        optimizer=optimizer,
        q_target_net=q_target_net,
        huber_delta=10.0,
    )
else:
    raise NotImplementedError(f"Unknown backbone '{backbone}'")

result = train_smt(
    train_set,
    eval_set,
    train_st,
    total_timesteps=200_000,
    solved_threshold=-110.0,
    unsolvable_threshold=-200.0,
    episodes_per_task=20,
    # Up to 11 tasks x 200 steps per evaluation, due every 20000 steps, but
    # only performed between scheduling iterations (3 tasks x 20 episodes)
    eval_freq=20_000,
    n_eval_episodes=1,
    get_policy=lambda result: GreedyPolicy(result.q_net),
    reset_st=reset_st,
    replay_buffer=replay_buffer,
    logger=logger,
    seed=seed,
)

# Evaluation
result_st = result.result
q_net = result_st.q_net


def policy(obs):
    return int(jnp.argmax(q_net(obs)))


base_env = gym.make(env_name, render_mode="human")
test_set = DiscreteTaskSet(
    base_env, set_context, contexts, context_aware=True, context=context
)

for task_id in range(len(test_set)):
    print(f"Evaluating task {task_id}")
    env = test_set.get_task(task_id)
    done = False
    infos = {}
    obs, _ = env.reset()
    while not done:
        action = policy(obs)
        next_obs, reward, termination, truncation, infos = env.step(action)
        done = termination or truncation
        obs = np.asarray(next_obs)
