from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn

from .windows import gather


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class SeqRegressor(nn.Module):
    """LSTM/GRU over a window, regress the value at the last step.

    residual=True adds the last input vector (first n_out channels) to the output,
    so the mapper only has to learn the DSCOVR->Wind *difference*.
    """

    def __init__(self, n_in, n_out, hidden=64, layers=2, rnn="lstm", dropout=0.1, residual=False):
        super().__init__()
        cell = nn.LSTM if rnn == "lstm" else nn.GRU
        self.rnn = cell(n_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_out))
        self.residual, self.n_out = residual, n_out

    def forward(self, x):
        h, _ = self.rnn(x)
        y = self.head(h[:, -1])
        return y + x[:, -1, : self.n_out] if self.residual else y


def fit_regressor(model, X, Y, ends, tgt, L, *, epochs, batch_size, lr, device, seed=0,
                  noise=0.0, log=print, name="model"):
    """X: (T,F) float32 normalised inputs, Y: (T,O) normalised targets.
    Window ending at ends[j] predicts Y[tgt[j]]."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(ends) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1))
    loss_fn = nn.SmoothL1Loss()
    for ep in range(epochs):
        perm = rng.permutation(len(ends))
        tot, n = 0.0, 0
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            xb = torch.from_numpy(gather(X, ends[b], L)).to(device)
            yb = torch.from_numpy(Y[tgt[b]]).to(device)
            if noise > 0:
                xb = xb + noise * torch.randn_like(xb)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
            n += len(b)
        log(f"  [{name}] epoch {ep + 1}/{epochs}  loss {tot / max(n, 1):.4f}")
    return model.eval()


@torch.no_grad()
def predict(model, X, ends, L, device, batch_size=2048) -> np.ndarray:
    model.to(device).eval()
    out = []
    for s in range(0, len(ends), batch_size):
        xb = torch.from_numpy(gather(X, ends[s:s + batch_size], L)).to(device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.n_out), dtype="float32")
