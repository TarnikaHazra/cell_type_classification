"""Shared report builder: runs.jsonl -> results.txt (ranked tables per stage, hyperparameter
effects, final test summary). Each model folder's analyze.py supplies its own columns."""
import json
import os
import statistics as st
import time

from data import CLASS_NAMES

METRICS = ["macro_f1", "bal_acc", "acc", "auc"]
REF_STAGES = {3: {1, 2}, 4: {1, 2, 3}}   # stage -> stages whose best run is shown as reference
EPOCH_STAGE, FINAL_STAGE, LONG_STAGE = 4, 5, 6
TOL = 0.005                              # budget rule: smallest budget within TOL of the best


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def best(runs, stages):
    return max((r for r in runs if r["stage"] in stages), key=lambda r: r["val"]["macro_f1"])


def select_budget(runs):
    """Epoch budget for the final stage: smallest budget (stage-4 runs + the 10-epoch reference)
    whose val macro-F1 is within TOL of the best budget."""
    cands = [r for r in runs if r["stage"] == EPOCH_STAGE] + [best(runs, REF_STAGES[EPOCH_STAGE])]
    top = max(r["val"]["macro_f1"] for r in cands)
    return min(r["config"]["epochs"] for r in cands if r["val"]["macro_f1"] >= top - TOL)


def header(cols):
    """cols: [(column title, config key, format spec such as '>3' or '<6g')]."""
    return (f"{'run':<12}" + " ".join(f"{h:{f.rstrip('g')}}" for h, _, f in cols)
            + f"  {'imbalance':<9}{'ep':>3}{'best':>5} | "
            + " ".join(f"{m:<6}" for m in ("mF1", "bAcc", "acc", "AUC")) + f" | {'params':>6} {'time':>6}")


def row(r, cols, note=""):
    c, v = r["config"], r["val"]
    return (f"{r['run_id']:<12}" + " ".join(f"{c[k]:{f}}" for _, k, f in cols)
            + f"  {c['imbalance']:<9}{r['epochs_run']:>3}{r['best_epoch']:>5} | "
            + " ".join(f"{v[m]:.4f}" for m in METRICS)
            + f" | {r['params'] / 1e6:5.2f}M {r['train_time_s'] / 60:5.1f}m{note}")


def marginals(rs, keys):
    out = ["", "Hyperparameter effect: mean val macro-F1 per value (n = runs)"]
    for k in keys:
        parts = []
        for v in sorted({r["config"][k] for r in rs}):
            f = [r["val"]["macro_f1"] for r in rs if r["config"][k] == v]
            parts.append(f"{v if isinstance(v, str) else format(v, 'g')}: {st.mean(f):.4f} (n={len(f)})")
        out.append(f"  {k:<14}" + "    ".join(parts))
    return out


def final_summary(rs):
    out = ["", "Test set (47,280 images):"]
    out += [f"  {r['run_id']:<12}" + "  ".join(f"{k} {r['test'][k]:.4f}" for k in METRICS) for r in rs]
    if len(rs) > 1:
        out.append(f"  {'mean+-std':<12}" + "  ".join(
            f"{k} {st.mean(r['test'][k] for r in rs):.4f}+-{st.stdev(r['test'][k] for r in rs):.4f}"
            for k in METRICS))
    support = [sum(row_) for row_ in rs[0]["test"]["confusion"]]
    out += ["", "Per-class test F1 (mean over seeds):"]
    out += [f"  {name:<32}{st.mean(r['test']['per_class_f1'][i] for r in rs):.4f}  (n={support[i]})"
            for i, name in enumerate(CLASS_NAMES)]
    out += ["", f"Confusion matrix {rs[0]['run_id']} (rows = true, columns = predicted; class order as above):"]
    out += ["  " + " ".join(f"{v:6d}" for v in row_) for row_ in rs[0]["test"]["confusion"]]
    return out


def write_report(runs_path, out_path, title, stage_titles, cols, legend):
    runs = load(runs_path)
    lines = [f"{title} - experiment results (auto-generated from runs.jsonl by analyze.py)",
             f"Updated {time.strftime('%Y-%m-%d %H:%M')} | runs: {len(runs)} | selection: val macro-F1",
             f"{legend}; ep = epochs run, best = best epoch;",
             "val metrics are at the best epoch; time = training minutes.", ""]
    for s, title_s in stage_titles.items():
        rs = [r for r in runs if r["stage"] == s]
        if not rs:
            continue
        lines += [title_s, header(cols), "-" * len(header(cols))]
        if s in REF_STAGES:
            lines.append(row(best(runs, REF_STAGES[s]), cols, "  <- reference"))
        if s == FINAL_STAGE:
            ordered = rs
        elif s == EPOCH_STAGE:
            ordered = sorted(rs, key=lambda r: r["config"]["epochs"])
        else:
            ordered = sorted(rs, key=lambda r: -r["val"]["macro_f1"])
        lines += [row(r, cols) for r in ordered]
        if s == 1 and len(rs) >= 4:
            lines += marginals(rs, [k for _, k, _ in cols])
        if s == EPOCH_STAGE:
            longest = max(rs, key=lambda r: r["config"]["epochs"])
            lines += ["", f"Val macro-F1 along {longest['run_id']}: " + ", ".join(
                f"ep{h['epoch']} {h['val_macro_f1']:.4f}" for h in longest["history"] if h["epoch"] % 5 == 0),
                f"Selected budget: {select_budget(runs)} epochs (smallest within {TOL} val macro-F1 of the best)"]
        if s == LONG_STAGE:
            for r in rs:
                lines += ["", f"Val macro-F1 along {r['run_id']} (ran {r['epochs_run']} of {r['config']['epochs']} epochs, "
                          f"best epoch {r['best_epoch']}): " + ", ".join(
                    f"ep{h['epoch']} {h['val_macro_f1']:.4f}" for h in r["history"]
                    if h["epoch"] % 10 == 0 or h["epoch"] == r["epochs_run"])]
        if s == FINAL_STAGE or (s == LONG_STAGE and all("test" in r for r in rs)):
            lines += final_summary(rs)
        lines.append("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
