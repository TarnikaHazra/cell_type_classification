"""Model-agnostic training: early stopping on val macro-F1; metrics; optional test evaluation."""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)

from data import NUM_CLASSES, augment, batches, normalize


def autocast(device):
    """bfloat16 mixed precision on GPU/MPS (~2x faster on Apple MPS, no loss scaling needed)."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ("mps", "cuda"))


@torch.no_grad()
def predict(model, x, batch_size=1024):
    """Class probabilities. Batch 1024: batch 4096 ran out of GPU memory for the patch-4 ViT."""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        with autocast(x.device):
            logits = model(normalize(x[i:i + batch_size]))
        out.append(torch.softmax(logits.float(), 1))
    probs = torch.cat(out).cpu().numpy()
    if not np.isfinite(probs).all():
        raise RuntimeError("non-finite predictions (GPU error or diverged training)")
    return probs


def metrics(probs, y, full=False):
    pred = probs.argmax(1)
    m = {"macro_f1": f1_score(y, pred, average="macro"),
         "bal_acc": balanced_accuracy_score(y, pred),
         "acc": accuracy_score(y, pred),
         "auc": roc_auc_score(y, probs, multi_class="ovr", average="macro"),
         "loss": -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean()}
    m = {k: round(float(v), 4) for k, v in m.items()}
    if full:
        m["per_class_f1"] = [round(float(v), 4) for v in f1_score(y, pred, average=None)]
        m["confusion"] = confusion_matrix(y, pred, labels=range(NUM_CLASSES)).tolist()
    return m


def train_eval(cfg, data, device, build_model, eval_test=False, ckpt_path=None, log=print):
    """cfg keys used here: optimizer lr weight_decay batch_size imbalance ('none'|'weighted'|
    'sampler') augment epochs patience seed; build_model(cfg) reads the model-specific keys."""
    torch.manual_seed(cfg["seed"])
    xtr, ytr = data["train"]
    n, bs = len(ytr), cfg["batch_size"]
    counts = torch.bincount(ytr, minlength=NUM_CLASSES).float().cpu()
    inv_freq = counts.sum() / (NUM_CLASSES * counts)
    sample_w = inv_freq[ytr.cpu()]                      # per-sample weights for the balanced sampler

    model = build_model(cfg).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=inv_freq.to(device) if cfg["imbalance"] == "weighted" else None)
    if cfg["optimizer"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True,
                              weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"],
                                                total_steps=cfg["epochs"] * math.ceil(n / bs))
    yva = data["val"][1].cpu().numpy()
    best, best_state, best_epoch, bad, history, t0 = None, None, 0, 0, [], time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        g = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch)
        order = (torch.multinomial(sample_w, n, replacement=True, generator=g)
                 if cfg["imbalance"] == "sampler" else torch.randperm(n, generator=g)).to(device)
        total = torch.zeros((), device=device)
        for step, (xb, yb) in enumerate(batches(xtr, ytr, bs, order)):
            if len(yb) < 2:                             # BatchNorm1d needs > 1 sample
                continue
            if step % 50 == 0 and device.type == "mps":
                # Bound the queue of in-flight GPU work: unsynchronized, the CPU runs ahead and
                # the queued ViT steps exhaust GPU memory (MPS out-of-memory error).
                torch.mps.synchronize()
            xb = normalize(xb)
            if cfg["augment"]:
                xb = augment(xb)
            with autocast(device):
                loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach() * len(yb)
        va = metrics(predict(model, data["val"][0]), yva)
        history.append({"epoch": epoch, "train_loss": round(total.item() / n, 4),
                        **{f"val_{k}": v for k, v in va.items()}})
        log(f"epoch {epoch:2d}  train_loss {history[-1]['train_loss']:.4f}  val_loss {va['loss']:.4f}  "
            f"val_macroF1 {va['macro_f1']:.4f}  val_acc {va['acc']:.4f}  ({time.time() - t0:.0f}s)")
        if best is None or va["macro_f1"] > best["macro_f1"]:
            best, best_epoch, bad = va, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    res = {"config": cfg, "params": sum(p.numel() for p in model.parameters()),
           "epochs_run": epoch, "best_epoch": best_epoch,
           "train_time_s": round(time.time() - t0, 1), "val": best, "history": history}
    if eval_test:
        res["test"] = metrics(predict(model, data["test"][0]), data["test"][1].cpu().numpy(), full=True)
    if ckpt_path:
        torch.save({k: v.cpu() for k, v in best_state.items()}, ckpt_path)
    if device.type == "mps":
        torch.mps.empty_cache()                         # free cached GPU memory between runs
    return res
