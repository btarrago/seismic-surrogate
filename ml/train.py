"""Train an ensemble of spectrum MLPs, record CNNs, or hybrids (record + spectrum).

Loss per batch (drift terms only on real stories of non-collapse runs):
  L = NLL(stories) + NLL(max drift) + lam * BCE(collapse)
  NLL(y; mu, sigma) = ln sigma + (y - mu)^2 / (2 sigma^2),  sigma = softplus(ls) + floor
During the first WARMUP epochs sigma is fixed at 1 (plain squared error) so the medians
settle before the network starts learning its uncertainty.

Targets are standardized with the training mean/std of ln max drift, so the network works
in units of ~1; evaluate.py converts back.

Usage:
    python -m ml.train --model mlp --seeds 5
    python -m ml.train --model cnn --seeds 5 --epochs 80 --patience 12
    python -m ml.train --model hybrid --seeds 5 --epochs 200 --patience 25 --out models_hybrid
    python -m ml.train --model mlp --features sa_T1     # ablation: same MLP, only Sa(T1) + building
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .models import build

SIGMA_FLOOR = 0.05


FEATURES = {
    "spectrum": ("spec", "dur", "bldg"),   # 50 ln Sa + ln D5-95 + 4 building params = 55
    "sa_T1": ("ln_sa_T1", "bldg"),         # ablation: same network, only ln Sa(T1) + building = 5
    "sa_avg": ("ln_sa_avg", "bldg"),       # ablation: only ln Sa_avg + building = 5
}


def load_data(path, features="spectrum", stats=None):
    """Load arrays and standardize them. stats=None computes the statistics from the training runs in
    this file; pass a checkpoint's stats to standardize a different dataset exactly as in training."""
    d = np.load(path)
    x_tab = np.concatenate([d[k] for k in FEATURES[features]], axis=1).astype(np.float32)
    x_bldg = d["bldg"].astype(np.float32)                               # (N, 4)
    split = d["split"]
    tr = split == 0
    # standardization stats from training runs only
    stats = stats if stats is not None else dict(
        tab_mu=x_tab[tr].mean(0), tab_sd=x_tab[tr].std(0) + 1e-6,
        bldg_mu=x_bldg[tr].mean(0), bldg_sd=x_bldg[tr].std(0) + 1e-6,
        rec_sd=float(d["rec"][tr].std()),
        y_mu=float(d["ymax"][tr & (d["c"] == 0)].mean()), y_sd=float(d["ymax"][tr & (d["c"] == 0)].std()),
    )
    data = dict(
        x_tab=(x_tab - stats["tab_mu"]) / stats["tab_sd"],
        x_bldg=(x_bldg - stats["bldg_mu"]) / stats["bldg_sd"],
        rec=d["rec"] / stats["rec_sd"],
        y=(d["y"] - stats["y_mu"]) / stats["y_sd"],
        ymax=(d["ymax"] - stats["y_mu"]) / stats["y_sd"],
        mask=d["mask"], c=d["c"], split=split,
    )
    return data, stats


def sigma_of(ls):
    return F.softplus(ls) + SIGMA_FLOOR


def nll(y, mu, ls, w, warmup):
    """Masked Gaussian NLL in ln-drift space. w: weights (0/1), same shape as y."""
    if warmup:
        per = 0.5 * (y - mu) ** 2
    else:
        s = sigma_of(ls)
        per = torch.log(s) + (y - mu) ** 2 / (2 * s ** 2)
    return (per * w).sum() / w.sum().clamp(min=1.0)


def loss_fn(out, b, warmup, lam=1.0):
    nc = 1.0 - b["c"]
    l_story = nll(b["y"], out["mu"], out["ls"], b["mask"] * nc[:, None], warmup)
    l_max = nll(b["ymax"], out["mu_max"], out["ls_max"], nc, warmup)
    l_col = F.binary_cross_entropy_with_logits(out["logit"], b["c"])
    return l_story + l_max + lam * l_col, dict(story=l_story.item(), max=l_max.item(), col=l_col.item())


def batches(data, idx, bs, shuffle, rng, model_type, augment):
    if shuffle:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        b = {k: torch.from_numpy(data[k][j]) for k in ("y", "ymax", "mask", "c")}
        # MLP and hybrid get the 55 tabular features; the CNN gets only the 4 building parameters
        b["x"] = torch.from_numpy(data["x_bldg" if model_type == "cnn" else "x_tab"][j])
        if model_type == "mlp":
            b["rec"] = None
        else:
            rec = data["rec"][j][:, None, :]
            if augment:  # random sign flip: a symmetric building responds identically to -a(t)
                rec = rec * rng.choice([-1.0, 1.0], size=(len(j), 1, 1)).astype(np.float32)
            b["rec"] = torch.from_numpy(np.ascontiguousarray(rec))
        yield b


def evaluate_loss(model, data, idx, model_type, bs=512):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for b in batches(data, idx, bs, False, None, model_type, False):
            out = model(b["x"], b["rec"])
            l, _ = loss_fn(out, b, warmup=False)
            tot += l.item() * len(b["c"])
            n += len(b["c"])
    return tot / n


def train_one(model_type, data, seed, epochs, patience, warmup, lr, bs, wd, verbose=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(model_type) if model_type == "cnn" else build(model_type, d_in=data["x_tab"].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tr = np.flatnonzero(data["split"] == 0)
    va = np.flatnonzero(data["split"] == 1)
    best, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for b in batches(data, tr, bs, True, rng, model_type, augment=(model_type != "mlp")):
            out = model(b["x"], b["rec"])
            loss, _ = loss_fn(out, b, warmup=ep < warmup)
            opt.zero_grad()
            loss.backward()
            opt.step()
        vl = evaluate_loss(model, data, va, model_type)
        if ep >= warmup:
            if vl < best - 1e-4:
                best, wait = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
        if verbose and (ep % 10 == 0 or wait == 0):
            print(f"  seed {seed} epoch {ep:3d}  val loss {vl:8.4f}  best {best:8.4f}  ({time.time()-t0:.1f}s/epoch)")
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model, best, ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "cnn", "hybrid"], required=True)
    ap.add_argument("--features", choices=list(FEATURES), default="spectrum",
                    help="MLP inputs: full spectrum, or an IM-only ablation (MLP only)")
    ap.add_argument("--data", default="data/arrays.npz")
    ap.add_argument("--out", default="models")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.model != "mlp" and a.features != "spectrum":
        ap.error("--features ablations apply to --model mlp only")

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    data, stats = load_data(a.data, a.features)
    tag = a.model if (a.model != "mlp" or a.features == "spectrum") else f"mlp-{a.features}"
    print(f"{a.model}: {(data['split']==0).sum()} train / {(data['split']==1).sum()} val runs")
    for s in range(a.seeds):
        t0 = time.time()
        model, best, n_ep = train_one(a.model, data, s, a.epochs, a.patience, a.warmup, a.lr, a.bs, a.wd)
        path = os.path.join(a.out, f"{tag}_seed{s}.pt")
        torch.save(dict(state=model.state_dict(), model_type=a.model, features=a.features, stats=stats, args=vars(a)), path)
        print(f"seed {s}: best val loss {best:.4f} after {n_ep} epochs, {(time.time()-t0)/60:.1f} min -> {path}")


if __name__ == "__main__":
    main()
