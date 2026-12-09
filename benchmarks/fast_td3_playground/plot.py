"""Plot evaluation curves of FastTD3 and PPO and print a summary table.

    python plot.py RUN_DIR [--out figure.png]

RUN_DIR contains <algo>_<env>_s<seed>.json files written by the training
scripts. Curves are interpolated on a common grid and shown as mean and
standard error over seeds, against environment transitions and against
training wall-clock time (excluding evaluation).
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load(run_dir):
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(path) as f:
            d = json.load(f)
        c = d["config"]
        label = c["algorithm"]
        if "preset" in c:
            label += f" ({c['preset']}{', bf16' if c.get('bf16') else ''})"
        groups[(c["env"], label)].append(d)
    return groups


def interpolate(runs, key, grid):
    ys = []
    for r in runs:
        x = np.array([p[key] for p in r["curve"]])
        y = np.array([p["eval_return"] for p in r["curve"]])
        yi = np.interp(grid, x, y, right=np.nan)
        ys.append(yi)
    return np.array(ys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    groups = load(args.run_dir)
    envs = sorted({env for env, _ in groups})

    fig, axes = plt.subplots(
        len(envs), 2, figsize=(10, 3.5 * len(envs)), squeeze=False
    )
    print(
        f"{'env':16s} {'algorithm':22s} {'seeds':>5s} {'steps':>8s} "
        f"{'time [s]':>9s} {'final':>14s} {'best':>8s} "
        f"{'t(90%) [s]':>11s} {'steps(90%)':>11s}"
    )
    for row, env in enumerate(envs):
        labels = sorted(label for e, label in groups if e == env)
        best = max(
            np.mean([max(p["eval_return"] for p in r["curve"]) for r in
                     groups[(env, label)]])
            for label in labels
        )
        for label in labels:
            runs = groups[(env, label)]
            for col, key in enumerate(["step", "walltime"]):
                x_max = min(r["curve"][-1][key] for r in runs)
                grid = np.linspace(0, x_max, 200)
                ys = interpolate(runs, key, grid)
                mean = np.nanmean(ys, axis=0)
                se = np.nanstd(ys, axis=0) / np.sqrt(len(runs))
                ax = axes[row, col]
                ax.plot(grid, mean, label=f"{label} (n={len(runs)})")
                ax.fill_between(grid, mean - se, mean + se, alpha=0.25)
            finals = np.array([r["curve"][-1]["eval_return"] for r in runs])
            bests = np.array(
                [max(p["eval_return"] for p in r["curve"]) for r in runs]
            )
            # first time / step at which a run reaches 90% of the best mean
            threshold = 0.9 * best
            t90, s90 = [], []
            for r in runs:
                hit = [p for p in r["curve"] if p["eval_return"] >= threshold]
                t90.append(hit[0]["walltime"] if hit else np.nan)
                s90.append(hit[0]["step"] if hit else np.nan)
            print(
                f"{env:16s} {label:22s} {len(runs):5d} "
                f"{np.mean([r['curve'][-1]['step'] for r in runs]):8.2e} "
                f"{np.mean([r['curve'][-1]['walltime'] for r in runs]):9.0f} "
                f"{finals.mean():7.1f}+-{finals.std():5.1f} "
                f"{bests.mean():8.1f} "
                f"{np.nanmedian(t90) if not np.all(np.isnan(t90)) else np.nan:11.0f} "
                f"{np.nanmedian(s90) if not np.all(np.isnan(s90)) else np.nan:11.2e}"
                f"  ({np.sum(~np.isnan(t90))}/{len(runs)} reach)"
            )
        axes[row, 0].set_title(f"{env}: return vs. transitions")
        axes[row, 0].set_xlabel("environment transitions")
        axes[row, 1].set_title(f"{env}: return vs. training time")
        axes[row, 1].set_xlabel("training wall-clock time [s]")
        for ax in axes[row]:
            ax.set_ylabel("evaluation return")
            ax.grid(alpha=0.3)
        axes[row, 0].legend(fontsize=8)
    fig.tight_layout()
    out = args.out or os.path.join(args.run_dir, "curves.png")
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main()
