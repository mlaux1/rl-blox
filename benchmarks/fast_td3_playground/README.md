# FastTD3 vs. PPO on MuJoCo Playground

Compares rl-blox's FastTD3 with Brax PPO (the PPO implementation and
hyperparameters of MuJoCo Playground) on DM Control tasks with 1024
parallel environments on one GPU.

## Setup

```bash
pip install -e ".[playground]"   # playground==0.2.0, the last JAX version
pip install matplotlib
```

MuJoCo Playground 0.2.0 depends on Brax 0.14, which needs a small shim for
recent JAX versions (`jax.device_put_replicated`); `train_brax_ppo.py`
installs it before importing Brax.

## Scripts

| Script | Purpose |
|---|---|
| `train_fast_td3.py` | FastTD3 with a hyperparameter preset (`--preset ref/tuned/dmc`), optional `--bf16` |
| `train_brax_ppo.py` | Brax PPO with Playground's `dm_control_suite_params`, optional `--lr-schedule ADAPTIVE_KL` |
| `plot.py` | mean and standard error over seeds against transitions and wall-clock time, summary table |
| `speed.py` | environment steps per second for both physics backends |
| `common.py` | physics backend per task (`jax` or `warp`, whichever is faster), number of evaluation environments |

Both training scripts write a JSON file with the evaluation curve
(deterministic policy, 128 environments, full episodes) over environment
transitions and training wall-clock time excluding evaluation.

```bash
python train_fast_td3.py --env CartpoleSwingup --preset dmc --bf16 --seed 0 --out runs/fasttd3_CartpoleSwingup_s0.json
python train_brax_ppo.py --env CartpoleSwingup --seed 0 --out runs/ppo_CartpoleSwingup_s0.json
python plot.py runs --out runs.png
```

Note that Brax PPO counts its budget per evaluation interval, so
`--num-evals` changes the number of environment steps. The default of 41
evaluations gives 393M steps.
