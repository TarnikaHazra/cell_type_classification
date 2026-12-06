"""Grad-CAM (CNN) and attention rollout (ViT) on the TissueMNIST test set, from the stage-5 seed-0
checkpoints. Question: where does each model look, and does it differ between correct and wrong
predictions? Inference only (no training). Writes saliency/results/saliency.txt,
saliency_summary.json and saliency_examples.png.   Run: python saliency/saliency.py"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from data import CLASS_NAMES, get_device, load_splits, normalize  # noqa: E402
from reporting import load  # noqa: E402

OUT = os.path.join(ROOT, "saliency", "results")
SEED, BATCH = 0, 512
NUC = 0.2                       # pixel / 255 > 0.2 = nucleus mask (same threshold as the EDA)
SHORT = ["Collecting duct", "Distal conv. tubule", "Glomerular endo.", "Interstitial endo.",
         "Leukocyte", "Podocyte", "Proximal tubule", "Thick asc. limb"]


def model_module(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_model", os.path.join(ROOT, folder, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(folder, device):
    run = next(r for r in load(os.path.join(ROOT, folder, "results", "runs.jsonl"))
               if r["run_id"] == f"S5-seed{SEED}")
    model = model_module(folder).build(run["config"]).to(device)
    model.load_state_dict(torch.load(os.path.join(ROOT, folder, "results", "checkpoints", f"S5-seed{SEED}.pt"),
                                     map_location=device))
    return model.eval()


def upsample(m):
    """B x 7 x 7 -> B x 28 x 28, each map scaled to max 1."""
    m = F.interpolate(m.unsqueeze(1), size=28, mode="bilinear", align_corners=False)[:, 0]
    return m / m.flatten(1).max(1).values.clamp_min(1e-8)[:, None, None]


def gradcam(model, x):
    """Grad-CAM on the last conv block (B x 256 x 7 x 7) for the predicted class, fp32."""
    acts = {}
    h = model.features.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    with torch.enable_grad():
        logits = model(normalize(x))
        pred = logits.argmax(1)
        score = logits.gather(1, pred[:, None]).sum()
        g = torch.autograd.grad(score, acts["a"])[0]
    h.remove()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1))
    return upsample(cam.detach()), pred.detach(), torch.softmax(logits.detach(), 1)


def attach_attention(model):
    """Make every encoder block record its head-averaged attention (B x 50 x 50)."""
    torch.backends.mha.set_fastpath_enabled(False)
    store = []
    for layer in model.encoder.layers:
        def _sa_block(x, attn_mask, key_padding_mask, is_causal=False, layer=layer):
            out, w = layer.self_attn(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
                                     need_weights=True, average_attn_weights=True)
            store.append(w)
            return layer.dropout1(out)
        layer._sa_block = _sa_block
    return store


def rollout(model, store, x):
    """Attention rollout (Abnar & Zuidema, 2020): residual-corrected attention multiplied over the
    8 blocks; the [CLS] row over the 49 patch tokens is the map."""
    store.clear()
    with torch.no_grad():
        logits = model(normalize(x))
    assert len(store) == len(model.encoder.layers), "attention hook not called"
    eye = torch.eye(store[0].shape[-1], device=x.device)
    R = None
    for A in store:
        A = A + eye
        A = A / A.sum(-1, keepdim=True)
        R = A if R is None else A @ R
    m = R[:, 0, 1:].reshape(-1, 7, 7)
    return upsample(m), logits.argmax(1), torch.softmax(logits, 1)


def stats(sal, x):
    """Per image: share of saliency mass on the nucleus, nucleus area, peak inside the (1 px dilated)
    nucleus, and the fraction of pixels holding 50% of the mass (spread)."""
    mask = (x.float() / 255 > NUC)
    dil = F.max_pool2d(mask.float().unsqueeze(1), 3, 1, 1)[:, 0] > 0
    tot = sal.flatten(1).sum(1).clamp_min(1e-8)
    share = (sal * mask).flatten(1).sum(1) / tot
    area = mask.float().flatten(1).mean(1)
    peak = sal.flatten(1).argmax(1)
    peak_in = dil.flatten(1).gather(1, peak[:, None])[:, 0]
    srt = sal.flatten(1).sort(1, descending=True).values
    cum = srt.cumsum(1) / tot[:, None]
    spread = ((cum < 0.5).sum(1) + 1).float() / 784
    return share, area, peak_in.float(), spread


def run_all(device):
    data = load_splits(device)
    x_test, y_test = data["test"]
    n = len(y_test)
    cnn, vit = load_model("cnn_experiments", device), load_model("vit_experiments", device)
    store = attach_attention(vit)
    res = {k: [] for k in ("cnn_pred", "cnn_conf", "cnn_share", "cnn_peak", "cnn_spread",
                           "vit_pred", "vit_conf", "vit_share", "vit_peak", "vit_spread", "area")}
    maps = {"cnn": [], "vit": []}
    t0 = time.time()
    for i in range(0, n, BATCH):
        xb = x_test[i:i + BATCH]
        cam, pc, prc = gradcam(cnn, xb)
        att, pv, prv = rollout(vit, store, xb)
        sc, area, kc, spc = stats(cam, xb)
        sv, _, kv, spv = stats(att, xb)
        for k, v in (("cnn_pred", pc), ("cnn_conf", prc.max(1).values), ("cnn_share", sc), ("cnn_peak", kc),
                     ("cnn_spread", spc), ("vit_pred", pv), ("vit_conf", prv.max(1).values), ("vit_share", sv),
                     ("vit_peak", kv), ("vit_spread", spv), ("area", area)):
            res[k].append(v.float().cpu())
        maps["cnn"].append((cam * 255).round().to(torch.uint8).cpu())
        maps["vit"].append((att * 255).round().to(torch.uint8).cpu())
        if i == 0:
            print(f"first batch: {time.time() - t0:.1f}s on {device.type}", flush=True)
        elif (i // BATCH) % 10 == 0:
            print(f"  {i + len(xb)}/{n}  {time.time() - t0:.0f}s", flush=True)
    res = {k: torch.cat(v).numpy() for k, v in res.items()}
    for k in ("cnn_pred", "vit_pred"):
        res[k] = res[k].astype(np.int64)
    maps = {k: torch.cat(v).numpy() for k, v in maps.items()}
    return res, maps, x_test.cpu().numpy(), y_test.cpu().numpy(), time.time() - t0


def main():
    os.makedirs(OUT, exist_ok=True)
    device = get_device()
    res, maps, X, y, secs = run_all(device)
    n = len(y)
    rc, rv = res["cnn_pred"] == y, res["vit_pred"] == y
    acc = {"cnn": rc.mean(), "vit": rv.mean()}
    print(f"test accuracy from checkpoints: CNN {acc['cnn']:.4f}  ViT {acc['vit']:.4f}  ({secs:.0f}s)")
    groups = {"all": np.ones(n, bool), "correct": None, "wrong": None,
              "both wrong": ~rc & ~rv, "only CNN right": rc & ~rv, "only ViT right": ~rc & rv}
    lines = ["Grad-CAM (CNN) vs. attention rollout (ViT) on the TissueMNIST test set (47,280 images)",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by saliency/saliency.py from the stage-5 seed-0 checkpoints",
             f"Device {device.type}; {secs:.0f} s. Checkpoint check: test accuracy CNN {acc['cnn']:.4f}, ViT {acc['vit']:.4f}",
             "", f"Nucleus = pixels brighter than {NUC} (0-1 scale); mean nucleus area = "
                 f"{res['area'].mean() * 100:.1f}% of the image (= share expected from a uniform map).",
             "share = saliency mass on the nucleus; peak = highest-saliency pixel inside the nucleus (1 px dilated);",
             "spread = fraction of the 28x28 pixels that holds 50% of the saliency mass (small = focused).", ""]
    summary = {"n": int(n), "area": float(res["area"].mean()), "acc": {k: float(v) for k, v in acc.items()}}
    hdr = f"{'group':<16}{'n':>7} | {'CNN share':>9} {'peak':>6} {'spread':>7} | {'ViT share':>9} {'peak':>6} {'spread':>7}"
    lines += [hdr, "-" * len(hdr)]
    for name, g in groups.items():
        for model, right in (("cnn", rc), ("vit", rv)):
            gg = {"correct": right, "wrong": ~right}.get(name, g)
            summary[f"{model}_{name}"] = {"n": int(gg.sum()), "share": float(res[f"{model}_share"][gg].mean()),
                                          "peak": float(res[f"{model}_peak"][gg].mean()),
                                          "spread": float(res[f"{model}_spread"][gg].mean())}
        c, v = summary[f"cnn_{name}"], summary[f"vit_{name}"]
        nn_ = f"{c['n']}" if name not in ("correct", "wrong") else f"{c['n']}/{v['n']}"
        lines.append(f"{name:<16}{nn_:>7} | {c['share']:9.3f} {c['peak']:6.3f} {c['spread']:7.3f} | "
                     f"{v['share']:9.3f} {v['peak']:6.3f} {v['spread']:7.3f}")
    lines += ["(correct / wrong rows: n = CNN / ViT; each model's own correct or wrong images)", "",
              "Per true class: mean saliency share on the nucleus (CNN / ViT) and nucleus area"]
    for k in range(8):
        g = y == k
        lines.append(f"  {CLASS_NAMES[k]:<32}{res['cnn_share'][g].mean():.3f} / {res['vit_share'][g].mean():.3f}"
                     f"   area {res['area'][g].mean():.3f}   n={g.sum()}")
    # agreement between the two maps: correlation of the two saliency maps per image
    cm_, vm_ = maps["cnn"].reshape(n, -1).astype(np.float32), maps["vit"].reshape(n, -1).astype(np.float32)
    cm_ -= cm_.mean(1, keepdims=True)
    vm_ -= vm_.mean(1, keepdims=True)
    corr = (cm_ * vm_).sum(1) / np.sqrt((cm_ ** 2).sum(1) * (vm_ ** 2).sum(1) + 1e-8)
    summary["map_corr"] = {k: float(corr[g].mean()) for k, g in
                           (("all", np.ones(n, bool)), ("both right", rc & rv), ("both wrong", ~rc & ~rv))}
    lines += ["", "Pixel-wise correlation between the CNN and ViT maps of the same image (mean): "
              + ", ".join(f"{k} {v:.3f}" for k, v in summary["map_corr"].items())]

    # ---- example figure: 6 columns (cases) x 3 rows (input, Grad-CAM, rollout)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    area, conf = res["area"], np.minimum(res["cnn_conf"], res["vit_conf"])
    ok = (area > 0.08) & (area < 0.45)
    cen = X.reshape(n, 28, 28)[:, 7:21, 7:21].astype(np.float32).mean((1, 2)) > X.reshape(n, 28, 28).mean((1, 2))

    def pick(cond, score):
        idx = np.where(cond & ok & cen)[0]
        return int(idx[np.argmax(score[idx])]) if len(idx) else None

    pc, pv = res["cnn_pred"], res["vit_pred"]
    cases = [("Both correct", pick((y == 0) & rc & rv, conf)),
             ("Both correct", pick((y == 2) & rc & rv, conf)),
             ("Both wrong", pick((y == 1) & (pc == 0) & (pv == 0), conf)),
             ("Both wrong", pick((y == 5) & (pc == 2) & (pv == 2), conf)),
             ("Only CNN correct", pick((y == 7) & rc & ~rv, res["cnn_conf"])),
             ("Only ViT correct", pick(~rc & rv, res["vit_conf"]))]
    cases = [(t, i) for t, i in cases if i is not None]
    stops = [(0.0, (6, 10, 24)), (0.35, (30, 58, 190)), (0.7, (110, 165, 255)), (1.0, (236, 244, 255))]
    dapi = LinearSegmentedColormap.from_list("dapi", [(t, tuple(c / 255 for c in col)) for t, col in stops])
    bg = "#060A18"
    fig, axes = plt.subplots(3, len(cases), figsize=(1.55 * len(cases) + 1.25, 5.0), facecolor=bg)
    fig.subplots_adjust(left=1.2 / (1.55 * len(cases) + 1.25), right=0.995, top=0.85, bottom=0.13, wspace=0.2, hspace=0.3)
    scale = np.percentile(X[:20000], 99.5)
    for j, (title, i) in enumerate(cases):
        img = X[i].astype(np.float32)
        mask = img / 255 > NUC
        axes[0, j].imshow(np.clip(img / scale, 0, 1), cmap=dapi, vmin=0, vmax=1, interpolation="nearest")
        for r, key in ((1, "cnn"), (2, "vit")):
            axes[r, j].imshow(maps[key][i] / 255, cmap="magma", vmin=0, vmax=1, interpolation="bilinear")
            axes[r, j].contour(mask.astype(float), levels=[0.5], colors="white", linewidths=0.7, alpha=0.9)
        axes[0, j].set_title(f"{title}\n{SHORT[y[i]]}", color="white", fontsize=10, pad=6)
        okc, okv = pc[i] == y[i], pv[i] == y[i]
        if okc and okv:
            lab = "both correct ✓"
        elif not okc and not okv and pc[i] == pv[i]:
            lab = f"both predict\n{SHORT[pc[i]]}"
        elif not okc and not okv:
            lab = f"CNN: {SHORT[pc[i]]}\nViT: {SHORT[pv[i]]}"
        elif not okc:
            lab = f"CNN predicts\n{SHORT[pc[i]]}"
        else:
            lab = f"ViT predicts\n{SHORT[pv[i]]}"
        axes[2, j].set_xlabel(lab, color="white" if okc and okv else "#FFA94D", fontsize=9, labelpad=6)
    for r, (lab, col) in enumerate((("Input\n(DAPI)", "white"), ("CNN\nGrad-CAM", "#9DB4FF"), ("ViT\nattention\nrollout", "#FFA94D"))):
        axes[r, 0].set_ylabel(lab, color=col, fontsize=10.5, rotation=0, ha="right", va="center", labelpad=12)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.savefig(os.path.join(OUT, "saliency_examples.png"), dpi=220, facecolor=bg)
    summary["examples"] = [{"case": t, "index": i, "true": int(y[i]), "cnn": int(pc[i]), "vit": int(pv[i])} for t, i in cases]
    lines += ["", "Examples in saliency_examples.png (test index, true, CNN pred, ViT pred):"]
    lines += [f"  {t:<18}{i:>6}  {CLASS_NAMES[y[i]]} -> CNN {CLASS_NAMES[pc[i]]}, ViT {CLASS_NAMES[pv[i]]}" for t, i in cases]
    with open(os.path.join(OUT, "saliency.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "saliency_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
