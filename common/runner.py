"""Shared experiment driver: runs the planned stages one by one. Resumable (finished runs are
skipped); writes one JSON line per run and refreshes the report after every run."""
import json
import os
import time

from data import get_device, load_splits
from reporting import load
from train import train_eval


def run_stages(stages, plan, build_model, res_dir, write_report):
    """plan(stage, runs) -> [(run_id, config, evaluate_on_test)]; test-evaluated (final) runs
    also save their best checkpoint."""
    runs_path = os.path.join(res_dir, "runs.jsonl")
    os.makedirs(os.path.join(res_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(res_dir, "checkpoints"), exist_ok=True)
    device = get_device()
    data = load_splits(device)
    for stage in stages:
        runs = load(runs_path)
        done = {r["run_id"] for r in runs}
        if stage > 1 and any(rid not in done for rid, _, _ in plan(stage - 1, runs)):
            print(f"Stage {stage - 1} is not finished; stopping before stage {stage}.")
            return
        for run_id, cfg, eval_test in plan(stage, runs):
            if run_id in done:
                continue
            with open(os.path.join(res_dir, "logs", f"{run_id}.log"), "w") as logf:
                def log(msg):
                    print(f"[{run_id}] {msg}", flush=True)
                    logf.write(msg + "\n")
                    logf.flush()
                log(json.dumps(cfg))
                ckpt = os.path.join(res_dir, "checkpoints", f"{run_id}.pt") if eval_test else None
                res = train_eval(cfg, data, device, build_model, eval_test, ckpt, log)
                res.update(run_id=run_id, stage=stage, device=device.type,
                           precision="bf16-autocast" if device.type in ("mps", "cuda") else "fp32",
                           finished=time.strftime("%Y-%m-%d %H:%M"))
                with open(runs_path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                write_report()
                log(f"done: val macro-F1 {res['val']['macro_f1']} in {res['train_time_s'] / 60:.1f} min")
    print("All requested stages finished.")
