"""Sequence VAE / plain autoencoder (anomaly detectors) and a GRU storm-probability classifier.

Every training loop here is NaN-guarded:
  * inputs are asserted finite before the first step,
  * log-variance is clamped, gradients are clipped,
  * a non-finite batch loss is skipped (and counted) instead of poisoning the weights,
  * if too many batches are skipped the run stops with an explanatory error rather than silently training garbage.
"""
from __future__ import annotations
import copy

import numpy as np
import torch
from torch import nn

from .windows import gather


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- models
class SeqVAE(nn.Module):
    """GRU encoder -> (mu, logvar) -> GRU decoder.  variational=False gives the plain-autoencoder baseline."""

    def __init__(self, n_feat: int, window: int, hidden: int = 64, zdim: int = 8, variational: bool = True):
        super().__init__()
        self.n_feat, self.window, self.hidden, self.zdim, self.variational = n_feat, window, hidden, zdim, variational
        self.enc = nn.GRU(n_feat, hidden, batch_first=True)
        self.to_mu = nn.Linear(hidden, zdim)
        self.to_lv = nn.Linear(hidden, zdim) if variational else None
        self.z2h = nn.Linear(zdim, hidden)
        self.dec = nn.GRU(zdim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_feat)

    def encode(self, x):
        _, h = self.enc(x)
        h = h[-1]
        mu = self.to_mu(h)
        lv = self.to_lv(h).clamp(-10.0, 4.0) if self.variational else torch.zeros_like(mu)
        return mu, lv

    def decode(self, z):
        h0 = torch.tanh(self.z2h(z)).unsqueeze(0).contiguous()
        inp = z.unsqueeze(1).expand(-1, self.window, -1).contiguous()
        y, _ = self.dec(inp, h0)
        return self.out(y)

    def forward(self, x, sample: bool = True):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if (self.variational and sample) else mu
        return self.decode(z), mu, lv


def vae_loss(x, recon, mu, lv, beta: float, variational: bool):
    """per-window: 0.5 * sum squared error + beta * KL(q(z|x) || N(0, I)); returned as batch means."""
    rec = 0.5 * ((recon - x) ** 2).sum(dim=(1, 2)).mean()
    mse = ((recon - x) ** 2).mean()
    if variational:
        kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(dim=1)).mean()
    else:
        kl = torch.zeros((), device=x.device)
    return rec + beta * kl, rec, kl, mse


class GRUClassifier(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.rnn = nn.GRU(n_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(self.drop(h[:, -1])).squeeze(-1)


# ----------------------------------------------------------------------------- guards
def assert_finite(name: str, a: np.ndarray) -> None:
    bad = ~np.isfinite(a)
    if bad.any():
        raise ValueError(f"{name}: {int(bad.sum())} non-finite values reached the model (shape {a.shape}). "
                         "This is a bug in the data preparation, not in the model.")


class _SkipCounter:
    def __init__(self, name):
        self.name, self.skipped, self.total = name, 0, 0

    def hit(self, ok: bool):
        self.total += 1
        self.skipped += (not ok)

    def check(self):
        if self.total and self.skipped / self.total > 0.2:
            raise RuntimeError(f"[{self.name}] {self.skipped}/{self.total} batches produced a non-finite loss. "
                               "Lower the learning rate (vae.lr / clf.lr) or check the input scaling.")


# ----------------------------------------------------------------------------- VAE / AE training
def train_autoencoder(model: SeqVAE, X, ends_tr, ends_va, *, epochs, batch_size, lr, beta, anneal_epochs,
                      patience, device, seed=0, log=print, name="vae"):
    """X: (T, F) float32, finite wherever a window is used. Windows ending at ends_* are the training samples."""
    set_seed(seed)
    L = model.window
    assert_finite(f"{name} train windows", gather(X, ends_tr[: min(len(ends_tr), 5000)], L))
    rng = np.random.default_rng(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    hist = {k: [] for k in ("train_loss", "val_loss", "train_rec", "val_rec", "train_kl", "val_kl", "train_mse", "val_mse", "beta")}
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    guard = _SkipCounter(name)
    for ep in range(epochs):
        b_now = beta * min(1.0, (ep + 1) / max(anneal_epochs, 1)) if model.variational else 0.0
        model.train()
        perm = rng.permutation(len(ends_tr))
        acc = np.zeros(4); n = 0
        for s in range(0, len(perm), batch_size):
            xb = torch.from_numpy(gather(X, ends_tr[perm[s:s + batch_size]], L)).to(device)
            recon, mu, lv = model(xb)
            loss, rec, kl, mse = vae_loss(xb, recon, mu, lv, b_now, model.variational)
            ok = bool(torch.isfinite(loss))
            guard.hit(ok)
            if not ok:
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            m = len(xb); n += m
            acc += m * np.array([loss.item(), rec.item(), kl.item(), mse.item()])
        guard.check()
        tr = acc / max(n, 1)
        va = eval_autoencoder(model, X, ends_va, device, beta if model.variational else 0.0)
        for k, v in zip(("train_loss", "train_rec", "train_kl", "train_mse"), tr):
            hist[k].append(float(v))
        for k, v in zip(("val_loss", "val_rec", "val_kl", "val_mse"), va):
            hist[k].append(float(v))
        hist["beta"].append(float(b_now))
        log(f"  [{name}] epoch {ep + 1:02d}/{epochs}  train loss {tr[0]:8.3f} (mse {tr[3]:.4f}, kl {tr[2]:6.2f})  "
            f"val loss {va[0]:8.3f} (mse {va[3]:.4f}, kl {va[2]:6.2f})  beta={b_now:.2f}")
        if ep + 1 >= anneal_epochs and np.isfinite(va[0]):      # only compare once beta has reached its final value
            if va[0] < best - 1e-4:
                best, best_state, bad = va[0], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    log(f"  [{name}] early stop at epoch {ep + 1}")
                    break
    model.load_state_dict(best_state)
    return model.eval(), hist


@torch.no_grad()
def eval_autoencoder(model, X, ends, device, beta, batch_size=2048):
    model.to(device).eval()
    acc = np.zeros(4); n = 0
    for s in range(0, len(ends), batch_size):
        xb = torch.from_numpy(gather(X, ends[s:s + batch_size], model.window)).to(device)
        recon, mu, lv = model(xb, sample=False)
        loss, rec, kl, mse = vae_loss(xb, recon, mu, lv, beta, model.variational)
        m = len(xb); n += m
        acc += m * np.array([loss.item(), rec.item(), kl.item(), mse.item()])
    return acc / max(n, 1) if n else np.full(4, np.nan)


@torch.no_grad()
def window_features(model: SeqVAE, X, ends, device, batch_size=2048):
    """Deterministic (posterior mean) per-window outputs: mse (reconstruction error), kl (latent anomaly), mu."""
    model.to(device).eval()
    mse, kl, mu_all = [], [], []
    for s in range(0, len(ends), batch_size):
        xb = torch.from_numpy(gather(X, ends[s:s + batch_size], model.window)).to(device)
        recon, mu, lv = model(xb, sample=False)
        mse.append(((recon - xb) ** 2).mean(dim=(1, 2)).cpu().numpy())
        kl.append((-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(dim=1)).cpu().numpy() if model.variational
                  else np.zeros(len(xb), dtype="float32"))
        mu_all.append(mu.cpu().numpy())
    if not mse:
        return np.zeros(0, "float32"), np.zeros(0, "float32"), np.zeros((0, model.zdim), "float32")
    out = [np.concatenate(a).astype("float32") for a in (mse, kl, mu_all)]
    return tuple(np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=-1e6) for a in out)


@torch.no_grad()
def reconstruct(model: SeqVAE, windows: np.ndarray, device):
    model.to(device).eval()
    x = torch.from_numpy(windows.astype("float32")).to(device)
    recon, mu, _ = model(x, sample=False)
    return recon.cpu().numpy(), mu.cpu().numpy()


@torch.no_grad()
def decode_latent(model: SeqVAE, z: np.ndarray, device):
    model.to(device).eval()
    return model.decode(torch.from_numpy(z.astype("float32")).to(device)).cpu().numpy()


# ----------------------------------------------------------------------------- classifier training
def _avg_precision(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def train_classifier(model: GRUClassifier, M, ends_tr, y_tr, ends_va, y_va, S, *, epochs, batch_size, lr,
                     patience, device, pos_weight=1.0, seed=0, log=print, name="clf"):
    """M: (T, D) float32 per-hour feature matrix; the window of S hours ending at ends[j] has label y[j]."""
    set_seed(seed)
    assert_finite(f"{name} features", gather(M, ends_tr[: min(len(ends_tr), 5000)], S))
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pw = torch.tensor(float(pos_weight), device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, best_state, bad = -np.inf, copy.deepcopy(model.state_dict()), 0
    guard = _SkipCounter(name)
    hist = {"train_loss": [], "val_ap": [], "val_loss": []}
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(ends_tr))
        tot, n = 0.0, 0
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            xb = torch.from_numpy(gather(M, ends_tr[b], S)).to(device)
            yb = torch.from_numpy(y_tr[b].astype("float32")).to(device)
            loss = lossf(model(xb), yb)
            ok = bool(torch.isfinite(loss))
            guard.hit(ok)
            opt.zero_grad(set_to_none=True)
            if not ok:
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b); n += len(b)
        guard.check()
        pv = predict_proba(model, M, ends_va, S, device) if len(ends_va) else np.zeros(0)
        vl = float(nn.functional.binary_cross_entropy(torch.from_numpy(np.clip(pv, 1e-6, 1 - 1e-6)).float(),
                                                      torch.from_numpy(y_va.astype("float32")))) if len(pv) else float("nan")
        ap = _avg_precision(y_va, pv) if len(pv) else float("nan")
        score = ap if np.isfinite(ap) else (-vl if np.isfinite(vl) else -np.inf)
        hist["train_loss"].append(tot / max(n, 1)); hist["val_ap"].append(ap); hist["val_loss"].append(vl)
        log(f"  [{name}] epoch {ep + 1:02d}/{epochs}  train loss {tot / max(n, 1):.4f}  val PR-AUC {ap:.4f}")
        if score > best + 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                log(f"  [{name}] early stop at epoch {ep + 1}")
                break
    model.load_state_dict(best_state)
    return model.eval(), hist


@torch.no_grad()
def predict_proba(model: GRUClassifier, M, ends, S, device, batch_size=4096) -> np.ndarray:
    model.to(device).eval()
    out = []
    for s in range(0, len(ends), batch_size):
        xb = torch.from_numpy(gather(M, ends[s:s + batch_size], S)).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    p = np.concatenate(out) if out else np.zeros(0, "float32")
    return np.nan_to_num(p.astype("float64"), nan=0.0, posinf=1.0, neginf=0.0)
