"""ViT report: results/runs.jsonl -> results/results.txt. Run: python analyze.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
from reporting import write_report  # noqa: E402

RUNS = os.path.join(HERE, "results", "runs.jsonl")
OUT = os.path.join(HERE, "results", "results.txt")
COLS = [("p", "patch", ">2"), ("dim", "dim", ">4"), ("L", "depth", ">2"), ("h", "heads", ">2"),
        ("lr", "lr", "<6g"), ("drop", "dropout", ">4")]
STAGES = {1: "STAGE 1 - random search: 12 configs, <=10 epochs, plain cross-entropy",
          2: "STAGE 2 - patch size x depth; other settings = best Stage-1 config",
          3: "STAGE 3 - class imbalance; reference = best Stage 1-2 run (imbalance = none)",
          4: "STAGE 4 - epoch budget (validation only): best S1-S3 config for 20 / 40 epochs, no early "
             "stopping; reference = its 10-epoch run",
          5: "STAGE 5 - final: best config at the selected epoch budget, 3 seeds, evaluated on TEST",
          6: "STAGE 6 - longer training: best config, 80-epoch OneCycle schedule, stop after 8 epochs without "
             "val improvement, seed 0, evaluated on TEST"}


def write():
    write_report(RUNS, OUT, "ViT on TissueMNIST", STAGES, COLS,
                 "p = patch size, dim = embedding size, L = encoder blocks, h = attention heads")


if __name__ == "__main__":
    write()
    print(open(OUT).read())
