"""CNN experiment plan (stages 1-6), run one by one; resumable.
Usage: python run_experiments.py [--stages 1,2,3,4,5]   (stage 6 = longer training, run with --stages 6)"""
import argparse
import itertools
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
from analyze import write  # noqa: E402
from model import build  # noqa: E402
from reporting import best, select_budget  # noqa: E402
from runner import run_stages  # noqa: E402

SPACE = {"depth": [3, 5], "kernel": [3, 5], "width": [32, 64], "optimizer": ["adamw", "sgd"],
         "lr": [1e-3, 3e-3, 1e-2], "batch_size": [128, 256], "dropout": [0.3, 0.5],
         "weight_decay": [1e-4, 5e-4]}
N_SEARCH, SEARCH_SEED = 20, 2026
FIXED = {"imbalance": "none", "augment": True, "epochs": 10, "patience": 3, "seed": 0}
BUDGETS = [20, 40]          # stage-4 epoch budgets; 10 epochs = the stage 1-3 reference run
LONG_EPOCHS, LONG_PATIENCE = 80, 8   # stage 6: 80-epoch schedule, stop after 8 epochs without improvement
SEEDS = [0, 1, 2]


def plan(stage, runs):
    """[(run_id, config, evaluate_on_test)] for a stage; later stages build on earlier results."""
    if stage == 1:
        grid = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
        picks = random.Random(SEARCH_SEED).sample(grid, N_SEARCH)
        return [(f"S1-{i:02d}", {**c, **FIXED}, False) for i, c in enumerate(picks, 1)]
    b = best(runs, set(range(1, min(stage, 4))))["config"]
    if stage == 2:
        return [(f"S2-d{d}k{k}", {**b, "depth": d, "kernel": k}, False) for d in (3, 5) for k in (3, 5)]
    if stage == 3:
        return [(f"S3-{m}", {**b, "imbalance": m}, False) for m in ("weighted", "sampler")]
    if stage == 4:      # epoch budget, validation only, no early stopping
        return [(f"S4-e{e}", {**b, "epochs": e, "patience": e}, False) for e in BUDGETS]
    if stage == 6:      # longer training on the best config: one seed, early stopping, test evaluated
        return [(f"S6-e{LONG_EPOCHS}", {**b, "epochs": LONG_EPOCHS, "patience": LONG_PATIENCE, "seed": 0}, True)]
    e = select_budget(runs)
    return [(f"S5-seed{s}", {**b, "epochs": e, "patience": e, "seed": s}, True) for s in SEEDS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="1,2,3,4,5")
    run_stages([int(s) for s in ap.parse_args().stages.split(",")], plan, build,
               os.path.join(HERE, "results"), write)
