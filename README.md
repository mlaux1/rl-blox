[![Tests](https://github.com/mlaux1/rl-blox/actions/workflows/test.yaml/badge.svg)](https://github.com/mlaux1/rl-blox/actions/workflows/test.yaml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![DOI](https://zenodo.org/badge/641058888.svg)](https://doi.org/10.5281/zenodo.15746631)

# RL-BLOX

<table>
  <tr>
    <td>
        This project contains modular implementations of various model-free and model-based RL algorithms and consists of deep neural network-based as well as tabular representation of Q-Values, policies, etc. which can be used interchangeably.
        The goal of this project is for the authors to learn by reimplementing various RL algorithms and to eventually provide an algorithmic toolbox for research purposes.
    </td>
    <td><img src="doc/source/_static/rl_blox_logo_v1.png" width=750px"/></td>
  </tr>
</table>

<img src="doc/source/_static/blox.svg" width="100%"/>

> [!CAUTION]
> This library is still experimental and under development. Using it may lead
> to experiencing bugs or changing interfaces. If you encounter any bugs or
> other issues, please let us know via the
> [issue tracker](https://github.com/mlaux1/rl-blox/issues). If you are an
> RL developer and want to collaborate, feel free to contact us.

## Design Principles

The implementation of this project follows the following principles:

1. Algorithms are functions!
2. Algorithms are implemented in single files.
3. Policies and values functions are data containers.

### Dependencies

1. Our environment interface is [Gymnasium](https://github.com/Farama-Foundation/Gymnasium).
2. We use [JAX](https://github.com/jax-ml/jax) for everything.
3. We use [Chex](https://github.com/google-deepmind/chex) to write reliable code.
4. For optimization algorithms we use [Optax](https://github.com/google-deepmind/optax).
5. For probability distributions we use [TensorFlow Probability](https://www.tensorflow.org/probability).
6. For all neural networks we use [Flax NNX](https://github.com/google/flax).
7. To save checkpoints we use [Orbax](https://github.com/google/orbax).

## Installation

### Install via PyPI

The easiest way to install is via PyPI:

```bash
pip install rl-blox
```

### Install from source

Alternatively, e.g. if you want to develop extensions for the library, you can
also install rl-blox from source:

```bash
git clone git@github.com:mlaux1/rl-blox.git
```

After cloning the repository, it is recommended to install the library in editable mode.

```bash
pip install -e .
```

### Optional dependencies

To be able to run the provided examples use `pip install 'rl-blox[examples]'`.

To enable logging with [MLflow](https://mlflow.org), use `pip install 'rl-blox[logging]'`.
The `AIMLogger` needs [aim](https://github.com/aimhubio/aim), which is not
included in the optional dependencies: it can only be installed with Python
3.12, and its UI has unfixed security advisories. Install it with
`pip install aim`.

You can install all optional dependencies using `pip install 'rl_blox[all]'`.

### Development setup

The development dependencies are
[dependency groups](https://packaging.python.org/en/latest/specifications/dependency-groups/),
which are not published on PyPI, so they need a clone of the repository. We
use [uv](https://docs.astral.sh/uv/). In the cloned repository,

```bash
uv sync
```

installs rl-blox in editable mode together with the `dev` group into `.venv`,
with the versions pinned in `uv.lock`. With pip 25.1 or newer,
`pip install -e . --group dev` installs the same packages without the pinned
versions.

## Algorithm Implementations

We currently provide implementations of the following algorithms:

| Algorithm | Original Paper |
| --------- | -------------- |
| Monte Carlo | [link](http://www.incompleteideas.net/book/the-book.html) |
| Q-learning | [link](https://link.springer.com/article/10.1007/BF00992698) |
| SARSA | [link](http://www.incompleteideas.net/book/the-book.html) |
| REINFORCE | [link](https://link.springer.com/article/10.1007/BF00992696) |
| Actor-Critic | [link](https://proceedings.neurips.cc/paper_files/paper/1999/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) |
| Dyna-Q | [link](http://incompleteideas.net/papers/sutton-90.pdf) |
| CMA-ES | [link](https://www.lri.fr/~hansen/cmaartic.pdf) |
| Double Q-learning | [link](https://proceedings.neurips.cc/paper_files/paper/2010/file/091d584fced301b442654dd8c23b3fc9-Paper.pdf) |
| DQN | [link](https://arxiv.org/abs/1312.5602) |
| Nature DQN | [link](https://www.nature.com/articles/nature14236) |
| DDQN | [link](https://arxiv.org/abs/1509.06461) |
| DDPG | [link](https://arxiv.org/abs/1509.02971) |
| PPO | [link](https://arxiv.org/abs/1707.06347) |
| TD3 | [link](https://arxiv.org/pdf/1802.09477) |
| SAC | [link](https://arxiv.org/abs/1801.01290) |
| PETS | [link](https://arxiv.org/abs/1805.12114) |
| LAP | [link](https://papers.neurips.cc/paper_files/paper/2020/file/a3bf6e4db673b6449c2f7d13ee6ec9c0-Paper.pdf) |
| TD7 | [link](https://arxiv.org/pdf/2306.02451) |
| MR.Q |[link](https://arxiv.org/abs/2501.16142) |
| Active Task Scheduling | [link](https://jmlr.org/papers/volume15/fabisch14a/fabisch14a.pdf) |
| SMT | [link](https://raw.githubusercontent.com/mlresearch/v235/main/assets/cho24d/cho24d.pdf) |
| PLR | [link](https://arxiv.org/abs/2010.03934) |
| SPaCE | [link](https://arxiv.org/abs/2106.05110) |
| DRATS | [link](https://arxiv.org/abs/2605.14350) |

## Getting Started

RL-BLOX relies on gymnasium's environment interface. This is an example with
the SAC RL algorithm.

```python
import gymnasium as gym

from rl_blox.algorithm.sac import create_sac_state, train_sac
from rl_blox.logging.checkpointer import OrbaxCheckpointer
from rl_blox.logging.logger import AIMLogger, LoggerList

env_name = "Pendulum-v1"
env = gym.make(env_name)
seed = 1
verbose = 1
env = gym.wrappers.RecordEpisodeStatistics(env)

hparams_models = dict(
    policy_hidden_nodes=[128, 128],
    policy_learning_rate=3e-4,
    q_hidden_nodes=[512, 512],
    q_learning_rate=1e-3,
    seed=seed,
)
hparams_algorithm = dict(
    total_timesteps=11_000,
    buffer_size=11_000,
    gamma=0.99,
    learning_starts=5_000,
)

if verbose:
    print(
        "This example uses the AIM logger. You will not see any output on "
        "stdout. Run 'aim up' to analyze the progress."
    )
checkpointer = OrbaxCheckpointer("/tmp/rl-blox/sac_example/", verbose=verbose)
logger = LoggerList([
    AIMLogger(),
    # uncomment to store checkpoints
    # checkpointer,
])
logger.define_experiment(
    env_name=env_name,
    algorithm_name="SAC",
    hparams=hparams_models | hparams_algorithm,
)
logger.define_checkpoint_frequency("policy", 1_000)

sac_state = create_sac_state(env, **hparams_models)
sac_result = train_sac(
    env,
    sac_state.policy,
    sac_state.policy_optimizer,
    sac_state.q,
    sac_state.q_optimizer,
    logger=logger,
    **hparams_algorithm,
)
env.close()
policy = sac_result.policy

# Do something with the trained policy...
```

## API Documentation

With Python 3.13 or newer, you can build the sphinx documentation with

```bash
uv sync --group doc
cd doc
uv run make html
```

The HTML documentation will be available under `doc/build/html/index.html`.

## Contributing

If you wish to report bugs, please use the [issue tracker](https://github.com/mlaux1/rl-blox/issues). If you would like to contribute to RL-BLOX, just open an issue or a
[pull request](https://github.com/mlaux1/rl-blox/pulls). The target branch for
merge requests is the development branch. The development branch will be merged to master for new releases. If you have
questions about the software, you should ask them in the discussion section.

The recommended workflow to add a new feature, add documentation, or fix a bug is the following:

- Push your changes to a branch (e.g. feature/x, doc/y, or fix/z) of your fork of the RL-BLOX repository.
- Open a pull request to the main branch.

It is forbidden to directly push to the main branch.

Please also check out our [contribution guide](https://github.com/mlaux1/rl-blox/blob/main/CONTRIBUTING.md)!

## Testing

Run the tests with

```bash
uv run pytest
```

For a coverage report, add `--cov --cov-report=html`.

## Releases

### Semantic Versioning

Semantic versioning must be used, that is, the major version number will be incremented when the API changes in a backwards incompatible way, the minor version will be incremented when new functionality is added in a backwards compatible manner, and the patch version is incremented for bugfixes, documentation, etc.

## Funding

This library is currently developed at the [Robotics Group](https://robotik.dfki-bremen.de/en/about-us/university-of-bremen-robotics-group.html) of the
[University of Bremen](http://www.uni-bremen.de/en.html) together with the
[Robotics Innovation Center](http://robotik.dfki-bremen.de/en/startpage.html) of the
[German Research Center for Artificial Intelligence (DFKI)](http://www.dfki.de) in Bremen.

<p float="left">
    <img src="doc/source/_static/Uni_Logo.png" height="100px" />
    <img src="doc/source/_static/DFKI_Logo.png" height="100px" />
</p>
