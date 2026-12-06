"""CNN vs. ViT on the test set, using the stage-5 checkpoints (one pair per seed): reproduce the
logged test macro-F1, McNemar's test, and error overlap. Writes comparison/comparison.txt.
Run: python comparison/compare.py"""
import importlib.util
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import chi2
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from data import get_device, load_splits  # noqa: E402
from reporting import load  # noqa: E402
from train import predict  # noqa: E402

SEEDS = [0, 1, 2]


def model_module(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_model", os.path.join(ROOT, folder, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_predictions(folder, seed, device, x_test):
    run = next(r for r in load(os.path.join(ROOT, folder, "results", "runs.jsonl"))
               if r["run_id"] == f"S5-seed{seed}")
    model = model_module(folder).build(run["config"]).to(device)
    model.load_state_dict(torch.load(os.path.join(ROOT, folder, "results", "checkpoints",
                                                  f"S5-seed{seed}.pt"), map_location=device))
    return predict(model, x_test).argmax(1), run["test"]["macro_f1"]


def main():
    device = get_device()
    x_test, y_test = load_splits(device)["test"]
    y = y_test.cpu().numpy()
    n = len(y)
    lines = ["CNN vs. ViT on the TissueMNIST test set (47,280 images), stage-5 models paired by seed",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by comparison/compare.py", "",
             "seed | macro-F1 CNN / ViT (logged) | both right | only CNN right | only ViT right | "
             "both wrong | McNemar chi2, p"]
    for s in SEEDS:
        pc, fc = test_predictions("cnn_experiments", s, device, x_test)
        pv, fv = test_predictions("vit_experiments", s, device, x_test)
        mc, mv = f1_score(y, pc, average="macro"), f1_score(y, pv, average="macro")
        rc, rv = pc == y, pv == y
        b, c = int((rc & ~rv).sum()), int((~rc & rv).sum())       # discordant pairs
        stat = (abs(b - c) - 1) ** 2 / (b + c)                     # with continuity correction
        p = chi2.sf(stat, 1)
        pct = lambda k: f"{k:6d} ({k / n * 100:4.1f}%)"            # noqa: E731
        lines.append(f"  {s}  | {mc:.4f} ({fc:.4f}) / {mv:.4f} ({fv:.4f}) | {pct(int((rc & rv).sum()))} | "
                     f"{pct(b)} | {pct(c)} | {pct(int((~rc & ~rv).sum()))} | {stat:7.1f}, "
                     f"{'<1e-300' if p == 0 else f'{p:.1e}'}")
    lines += ["", "Recomputed macro-F1 should match the logged value in brackets (checkpoint check).",
              "McNemar: H0 = both models have the same error rate; chi2 with continuity correction, 1 dof."]
    out = os.path.join(ROOT, "comparison", "comparison.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
