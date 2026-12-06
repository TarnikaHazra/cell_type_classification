"""CNN report: results/runs.jsonl -> results/results.txt. Run: python analyze.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
from reporting import write_report  # noqa: E402

RUNS = os.path.join(HERE, "results", "runs.jsonl")
OUT = os.path.join(HERE, "results", "results.txt")
COLS = [("d", "depth", ">2"), ("k", "kernel", ">2"), ("w", "width", ">3"), ("opt", "optimizer", "<5"),
        ("lr", "lr", "<6g"), ("bs", "batch_size", ">3"), ("drop", "dropout", ">4"),
        ("wd", "weight_decay", "<6g")]
STAGES = {1: "STAGE 1 - random search: 20 configs, <=10 epochs, plain cross-entropy",
          2: "STAGE 2 - depth x kernel; other settings = best Stage-1 config",
          3: "STAGE 3 - class imbalance; reference = best Stage 1-2 run (imbalance = none)",
          4: "STAGE 4 - epoch budget (validation only): best S1-S3 config for 20 / 40 epochs, no early "
             "stopping; reference = its 10-epoch run",
          5: "STAGE 5 - final: best config at the selected epoch budget, 3 seeds, evaluated on TEST",
          6: "STAGE 6 - longer training: best config, 80-epoch OneCycle schedule, stop after 8 epochs without "
             "val improvement, seed 0, evaluated on TEST"}


def write():
    write_report(RUNS, OUT, "CNN on TissueMNIST", STAGES, COLS,
                 "d = conv layers, k = kernel, w = base width")


if __name__ == "__main__":
    write()
    print(open(OUT).read())
