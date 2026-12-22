"""Optional PyTorch accelerator baselines on *fictional mathematical* systems.

AUXILIARY DIAGNOSTIC — NOT AN OFFICIAL BIOTWINBENCH RESULT.

Tiny CPU-bounded models (graph message passing, neural ODE Euler unroll,
ensemble / last-layer Bayesian uncertainty, tiny ViT + sequence fusion) fitted
to synthetic ring-lattice oscillators, twisted-cubic flows, and rasterized
phase tiles. They do not score BioTwinBench suites, do not use gold labels,
are not clinical advice, and are not a real or remote wet-lab protocol.

Requires optional PyTorch. No torch-geometric, torchdiffeq, or other installs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from typing import Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # optional accelerator
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

DISCLAIMER = (
    "AUXILIARY DIAGNOSTIC on fictional mathematical systems only. "
    "Not an official BioTwinBench result, not clinical advice, not a real wet lab."
)

SMOKE: dict[str, Any] = {
    "n_train": 8,
    "n_hold": 4,
    "n_nodes": 4,
    "n_steps": 8,
    "ode_dim": 3,
    "img": 8,
    "patch": 4,
    "seq_len": 8,
    "hidden": 8,
    "epochs": 2,
    "ensemble": 3,
    "lr": 2e-2,
    "threads": 1,
    "device": "cpu",
}


# ---------------------------------------------------------------------------
# Fictional mathematical systems (stdlib; no biology claims)
# ---------------------------------------------------------------------------


def _rk4(f, t: float, x: list[float], dt: float) -> list[float]:
    def add(a: list[float], b: list[float], s: float) -> list[float]:
        return [ai + s * bi for ai, bi in zip(a, b)]

    k1 = f(t, x)
    k2 = f(t + 0.5 * dt, add(x, k1, 0.5 * dt))
    k3 = f(t + 0.5 * dt, add(x, k2, 0.5 * dt))
    k4 = f(t + dt, add(x, k3, dt))
    return [xi + (dt / 6.0) * (a + 2 * b + 2 * c + d) for xi, a, b, c, d in zip(x, k1, k2, k3, k4)]


def ring_lattice_adj(n: int) -> tuple[tuple[float, ...], ...]:
    rows: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        rows[i][(i + 1) % n] = 1.0
        rows[i][(i - 1) % n] = 0.6
    rows[0][n // 2] = 0.8
    return tuple(tuple(r) for r in rows)


@dataclass(frozen=True)
class GraphOscillator:
    """Ring-lattice tanh oscillator. Fictional; not an organ-network model."""

    system_id: str
    adj: tuple[tuple[float, ...], ...]
    decay: tuple[float, ...]
    couple: float
    omega: float
    x0: tuple[float, ...]


def make_graph_family(n_train: int, n_hold: int, n_nodes: int, seed: int) -> tuple[list[GraphOscillator], list[GraphOscillator]]:
    rng = random.Random(seed)
    adj = ring_lattice_adj(n_nodes)
    specs: list[GraphOscillator] = []
    for k in range(n_train + n_hold):
        decay = tuple(0.35 + 0.45 * rng.random() for _ in range(n_nodes))
        couple = 0.15 + 0.35 * rng.random()
        omega = 0.7 + 0.9 * rng.random()
        x0 = tuple(rng.uniform(-0.8, 0.8) for _ in range(n_nodes))
        split = "train" if k < n_train else "hold"
        specs.append(
            GraphOscillator(
                system_id=f"graph-{split}-{k:03d}",
                adj=adj,
                decay=decay,
                couple=couple,
                omega=omega,
                x0=x0,
            )
        )
    return specs[:n_train], specs[n_train:]


def simulate_graph(spec: GraphOscillator, n_steps: int, dt: float = 0.12) -> list[list[float]]:
    def f(t: float, x: list[float]) -> list[float]:
        n = len(x)
        out: list[float] = []
        for i in range(n):
            msg = sum(spec.adj[i][j] * math.tanh(x[j]) for j in range(n))
            drive = 0.18 * math.sin(spec.omega * t + 0.4 * i)
            out.append(-spec.decay[i] * x[i] + spec.couple * msg + drive)
        return out

    x = list(spec.x0)
    traj = [list(x)]
    t = 0.0
    for _ in range(n_steps - 1):
        x = _rk4(f, t, x, dt)
        x = [max(-3.0, min(3.0, v)) for v in x]
        traj.append(x)
        t += dt
    return traj


@dataclass(frozen=True)
class CubicFlow:
    """Twisted cubic flow. Fictional; not a published biological ODE."""

    system_id: str
    p: float
    q: float
    r: float
    s: float
    x0: tuple[float, float, float]


def make_ode_family(n_train: int, n_hold: int, seed: int) -> tuple[list[CubicFlow], list[CubicFlow]]:
    rng = random.Random(seed + 17)
    specs: list[CubicFlow] = []
    for k in range(n_train + n_hold):
        split = "train" if k < n_train else "hold"
        specs.append(
            CubicFlow(
                system_id=f"cubic-{split}-{k:03d}",
                p=0.45 + 0.4 * rng.random(),
                q=0.25 + 0.35 * rng.random(),
                r=0.30 + 0.4 * rng.random(),
                s=0.08 + 0.12 * rng.random(),
                x0=(rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(-0.5, 0.5)),
            )
        )
    return specs[:n_train], specs[n_train:]


def simulate_cubic(spec: CubicFlow, n_steps: int, dt: float = 0.12) -> list[list[float]]:
    def f(t: float, xyz: list[float]) -> list[float]:
        x, y, z = xyz
        return [
            -spec.p * x + spec.q * y * z,
            -spec.p * y + spec.q * z * x,
            -spec.r * z - spec.q * x * y + spec.s * math.sin(t),
        ]

    x = list(spec.x0)
    traj = [list(x)]
    t = 0.0
    for _ in range(n_steps - 1):
        x = _rk4(f, t, x, dt)
        x = [max(-3.0, min(3.0, v)) for v in x]
        traj.append(x)
        t += dt
    return traj


def render_phase_tile(x: float, y: float, z: float, size: int = 8) -> list[list[float]]:
    cx = (x + 2.0) / 4.0 * (size - 1)
    cy = (y + 2.0) / 4.0 * (size - 1)
    spread = 1.4 + 0.5 * abs(z)
    img: list[list[float]] = []
    for i in range(size):
        row: list[float] = []
        for j in range(size):
            d2 = (i - cy) ** 2 + (j - cx) ** 2
            row.append(math.exp(-d2 / spread))
        img.append(row)
    return img


@dataclass(frozen=True)
class PhaseTileSample:
    system_id: str
    image: tuple[tuple[float, ...], ...]
    sequence: tuple[float, ...]
    target: float


def make_multimodal_family(
    n_train: int,
    n_hold: int,
    n_steps: int,
    img: int,
    seed: int,
) -> tuple[list[PhaseTileSample], list[PhaseTileSample]]:
    train_ode, hold_ode = make_ode_family(n_train, n_hold, seed + 91)
    samples: list[PhaseTileSample] = []
    for spec in train_ode + hold_ode:
        traj = simulate_cubic(spec, n_steps)
        mid = traj[len(traj) // 2]
        tile = render_phase_tile(mid[0], mid[1], mid[2], size=img)
        half = max(2, n_steps // 2)
        seq = tuple(row[2] for row in traj[:half])
        target = float(traj[-1][2])
        samples.append(
            PhaseTileSample(
                system_id=spec.system_id.replace("cubic", "tile"),
                image=tuple(tuple(r) for r in tile),
                sequence=seq,
                target=target,
            )
        )
    return samples[:n_train], samples[n_train:]


def split_ids(train: list[Any], hold: list[Any]) -> dict[str, list[str]]:
    return {
        "train_ids": [s.system_id for s in train],
        "holdout_ids": [s.system_id for s in hold],
    }


def assert_disjoint_split(train: list[Any], hold: list[Any]) -> None:
    a = {s.system_id for s in train}
    b = {s.system_id for s in hold}
    if not a.isdisjoint(b):
        raise ValueError(f"train/holdout leakage: {a & b}")
    if not a or not b:
        raise ValueError("empty train or holdout split")


# ---------------------------------------------------------------------------
# Simple stdlib baselines
# ---------------------------------------------------------------------------


def mse(pred: list[float], gold: list[float]) -> float:
    if not pred:
        return 0.0
    return sum((p - g) ** 2 for p, g in zip(pred, gold)) / len(pred)


def persist_predict(hist: list[list[float]]) -> list[float]:
    return list(hist[-1])


def mean_predict(train_last: list[list[float]], dim: int) -> list[float]:
    if not train_last:
        return [0.0] * dim
    out = [0.0] * dim
    for row in train_last:
        for i, v in enumerate(row):
            out[i] += v
    return [v / len(train_last) for v in out]


def _gauss_solve(a_in: list[list[float]], b_in: list[float]) -> list[float]:
    n = len(b_in)
    a = [row[:] + [b_in[i]] for i, row in enumerate(a_in)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[piv] = a[piv], a[i]
        diag = a[i][i] if abs(a[i][i]) > 1e-12 else 1e-12
        scale = 1.0 / diag
        for j in range(i, n + 1):
            a[i][j] *= scale
        for r in range(n):
            if r == i:
                continue
            fac = a[r][i]
            for j in range(i, n + 1):
                a[r][j] -= fac * a[i][j]
    return [row[-1] for row in a]


def ridge_fit_predict(x_train: list[list[float]], y_train: list[float], x_test: list[list[float]], lam: float = 1e-2) -> list[float]:
    if not x_train:
        return [0.0] * len(x_test)
    p = len(x_train[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(x_train, y_train):
        for i in range(p):
            xty[i] += row[i] * yi
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    for i in range(p):
        xtx[i][i] += lam
    w = _gauss_solve(xtx, xty)
    return [sum(wi * xj for wi, xj in zip(w, row)) for row in x_test]


def graph_baseline_bundle(train: list[GraphOscillator], hold: list[GraphOscillator], n_steps: int) -> dict[str, float]:
    train_traj = [simulate_graph(s, n_steps) for s in train]
    hold_traj = [simulate_graph(s, n_steps) for s in hold]
    gold = [t[-1][i] for t in hold_traj for i in range(len(t[-1]))]
    persist = [v for t in hold_traj for v in persist_predict(t[:-1])]
    mu = mean_predict([t[-1] for t in train_traj], len(train_traj[0][-1]))
    mean_flat = [v for row in [mu] * len(hold_traj) for v in row]
    x_tr = [[1.0, *t[-2]] for t in train_traj]
    y_tr_cols = list(zip(*[t[-1] for t in train_traj]))
    x_te = [[1.0, *t[-2]] for t in hold_traj]
    linear_cols = [ridge_fit_predict(x_tr, list(col), x_te) for col in y_tr_cols]
    linear = [linear_cols[j][i] for i in range(len(hold_traj)) for j in range(len(linear_cols))]
    return {
        "persist_holdout_mse": mse(persist, gold),
        "mean_holdout_mse": mse(mean_flat, gold),
        "linear_ar_holdout_mse": mse(linear, gold),
        "n_hold": float(len(hold)),
        "n_train": float(len(train)),
    }


def ode_baseline_bundle(train: list[CubicFlow], hold: list[CubicFlow], n_steps: int) -> dict[str, float]:
    train_traj = [simulate_cubic(s, n_steps) for s in train]
    hold_traj = [simulate_cubic(s, n_steps) for s in hold]
    gold = [t[-1][i] for t in hold_traj for i in range(3)]
    persist = [v for t in hold_traj for v in persist_predict(t[:1])]
    mu = mean_predict([t[-1] for t in train_traj], 3)
    mean_flat = [v for _ in hold_traj for v in mu]
    x_tr = [[1.0, *t[0]] for t in train_traj]
    y_cols = list(zip(*[t[-1] for t in train_traj]))
    x_te = [[1.0, *t[0]] for t in hold_traj]
    linear_cols = [ridge_fit_predict(x_tr, list(col), x_te) for col in y_cols]
    linear = [linear_cols[j][i] for i in range(len(hold_traj)) for j in range(3)]
    return {
        "persist_holdout_mse": mse(persist, gold),
        "mean_holdout_mse": mse(mean_flat, gold),
        "linear_ar_holdout_mse": mse(linear, gold),
    }


def vit_baseline_bundle(train: list[PhaseTileSample], hold: list[PhaseTileSample]) -> dict[str, float]:
    gold = [s.target for s in hold]
    persist = [s.sequence[-1] for s in hold]
    mu = sum(s.target for s in train) / max(1, len(train))
    mean_pred = [mu] * len(hold)
    x_tr = [[1.0, s.sequence[-1], sum(s.sequence) / len(s.sequence)] for s in train]
    y_tr = [s.target for s in train]
    x_te = [[1.0, s.sequence[-1], sum(s.sequence) / len(s.sequence)] for s in hold]
    linear = ridge_fit_predict(x_tr, y_tr, x_te)
    return {
        "persist_holdout_mse": mse(persist, gold),
        "mean_holdout_mse": mse(mean_pred, gold),
        "linear_seq_holdout_mse": mse(linear, gold),
    }


# ---------------------------------------------------------------------------
# Optional PyTorch models (tiny, CPU-first)
# ---------------------------------------------------------------------------


def configure_torch(device: str, threads: int) -> Any:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is not installed; learning baselines are optional.")
    torch.set_num_threads(max(1, int(threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return torch.device(device)


def _finite_mse(pred: Any, gold: Any) -> float:
    loss = F.mse_loss(pred, gold)
    val = float(loss.detach().cpu().item())
    if not math.isfinite(val):
        raise ValueError("non-finite loss")
    return val


if HAS_TORCH:

    class MPNN(nn.Module):
        """One-step dense message passing on a known adjacency (no torch-geometric)."""

        def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
            super().__init__()
            self.msg = nn.Sequential(nn.Linear(in_dim * 2, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
            self.upd = nn.Sequential(nn.Linear(in_dim + hidden, hidden), nn.Tanh(), nn.Linear(hidden, out_dim))

        def forward(self, x: Any, adj: Any) -> Any:
            # x: (B, N, F), adj: (N, N)
            _b, n, _f = x.shape
            xi = x.unsqueeze(2).expand(-1, n, n, -1)
            xj = x.unsqueeze(1).expand(-1, n, n, -1)
            m = self.msg(torch.cat([xi, xj], dim=-1)) * adj.view(1, n, n, 1)
            deg = adj.sum(dim=1).clamp(min=1.0).view(1, n, 1)
            agg = m.sum(dim=2) / deg
            return self.upd(torch.cat([x, agg], dim=-1))

    class NeuralODE(nn.Module):
        """Learned vector field with Euler unroll (no torchdiffeq)."""

        def __init__(self, dim: int, hidden: int) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim + 1, hidden), nn.Tanh(), nn.Linear(hidden, dim))

        def f(self, t: Any, x: Any) -> Any:
            return self.net(torch.cat([x, t], dim=-1))

        def forward(self, x0: Any, n_steps: int, dt: float = 0.12) -> Any:
            x = x0
            xs = [x]
            for k in range(n_steps - 1):
                t = torch.full((x.shape[0], 1), k * dt, device=x.device, dtype=x.dtype)
                x = x + dt * self.f(t, x)
                xs.append(x)
            return torch.stack(xs, dim=1)

    class TinyViT(nn.Module):
        def __init__(self, img: int, patch: int, dim: int, heads: int = 2) -> None:
            super().__init__()
            self.patch = patch
            n_patches = (img // patch) ** 2
            self.proj = nn.Linear(patch * patch, dim)
            self.cls = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos = nn.Parameter(0.02 * torch.randn(1, n_patches + 1, dim))
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
            self.n1 = nn.LayerNorm(dim)
            self.n2 = nn.LayerNorm(dim)

        def forward(self, img: Any) -> Any:
            b, h, w = img.shape
            p = self.patch
            patches = img.unfold(1, p, p).unfold(2, p, p).contiguous()
            patches = patches.view(b, -1, p * p)
            tok = self.proj(patches)
            cls = self.cls.expand(b, -1, -1)
            x = torch.cat([cls, tok], dim=1) + self.pos
            a, _ = self.attn(self.n1(x), self.n1(x), self.n1(x), need_weights=False)
            x = x + a
            x = x + self.ff(self.n2(x))
            return x[:, 0]

    class MultiModalFusion(nn.Module):
        def __init__(self, img: int, patch: int, seq_len: int, dim: int) -> None:
            super().__init__()
            self.vit = TinyViT(img, patch, dim, heads=2)
            self.seq = nn.Sequential(nn.Linear(seq_len, dim), nn.Tanh())
            self.head = nn.Linear(dim * 2, 1)

        def forward(self, image: Any, sequence: Any) -> Any:
            vis = self.vit(image)
            seq = self.seq(sequence)
            return self.head(torch.cat([vis, seq], dim=-1)).squeeze(-1)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)


def train_mpnn(train: list[GraphOscillator], hold: list[GraphOscillator], cfg: dict[str, Any], device: Any) -> dict[str, Any]:
    n_steps = int(cfg["n_steps"])
    hidden = int(cfg["hidden"])
    epochs = int(cfg["epochs"])
    adj = torch.tensor(train[0].adj, dtype=torch.float32, device=device)
    x_tr = torch.tensor([simulate_graph(s, n_steps) for s in train], dtype=torch.float32, device=device)
    x_ho = torch.tensor([simulate_graph(s, n_steps) for s in hold], dtype=torch.float32, device=device)
    # (B, T, N) -> (B*(T-1), N, 1)
    def pairs(x: Any) -> tuple[Any, Any]:
        src = x[:, :-1, :].reshape(-1, x.shape[-1], 1)
        dst = x[:, 1:, :].reshape(-1, x.shape[-1], 1)
        return src, dst

    src, dst = pairs(x_tr)
    src_h, dst_h = pairs(x_ho)
    model = MPNN(1, hidden, 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    train_mse = 0.0
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(src, adj)
        loss = F.mse_loss(pred, dst)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_mse = float(loss.detach().cpu().item())
    model.eval()
    with torch.no_grad():
        hold_mse = _finite_mse(model(src_h, adj), dst_h)
        # Same features, different adjacency must change messages.
        shuffled = adj.transpose(0, 1).contiguous()
        delta = float((model(src_h[:2], adj) - model(src_h[:2], shuffled)).abs().mean().cpu())
    return {
        "train_mse": train_mse,
        "holdout_mse": hold_mse,
        "message_passing_adj_sensitivity": delta,
        "params": sum(p.numel() for p in model.parameters()),
    }


def train_neural_ode(train: list[CubicFlow], hold: list[CubicFlow], cfg: dict[str, Any], device: Any) -> dict[str, Any]:
    n_steps = int(cfg["n_steps"])
    dim = int(cfg["ode_dim"])
    hidden = int(cfg["hidden"])
    epochs = int(cfg["epochs"])
    tr = torch.tensor([simulate_cubic(s, n_steps) for s in train], dtype=torch.float32, device=device)
    ho = torch.tensor([simulate_cubic(s, n_steps) for s in hold], dtype=torch.float32, device=device)
    model = NeuralODE(dim, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    train_mse = 0.0
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(tr[:, 0, :], n_steps)
        loss = F.mse_loss(pred, tr)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_mse = float(loss.detach().cpu().item())
    model.eval()
    with torch.no_grad():
        hold_mse = _finite_mse(model(ho[:, 0, :], n_steps), ho)
    return {
        "train_mse": train_mse,
        "holdout_mse": hold_mse,
        "params": sum(p.numel() for p in model.parameters()),
        "integrator": "euler",
    }


def _bayes_last_layer(phi_tr: Any, y_tr: Any, phi_te: Any, noise_var: float = 0.08, prior: float = 1.0) -> tuple[Any, Any]:
    # y = phi w + eps, w ~ N(0, prior^{-1} I)
    feat = phi_tr.shape[1]
    xtx = phi_tr.T @ phi_tr
    prec = prior * torch.eye(feat, device=phi_tr.device, dtype=phi_tr.dtype) + xtx / noise_var
    w_mean = torch.linalg.solve(prec, (phi_tr.T @ y_tr.unsqueeze(-1)) / noise_var).squeeze(-1)
    cov = torch.linalg.inv(prec)
    mean = phi_te @ w_mean
    var = noise_var + torch.sum(phi_te * (phi_te @ cov), dim=-1)
    return mean, torch.sqrt(var.clamp(min=1e-8))


def train_uncertainty(train: list[CubicFlow], hold: list[CubicFlow], cfg: dict[str, Any], device: Any) -> dict[str, Any]:
    n_steps = int(cfg["n_steps"])
    dim = int(cfg["ode_dim"])
    hidden = int(cfg["hidden"])
    epochs = max(1, int(cfg["epochs"]))
    n_ens = int(cfg["ensemble"])
    tr = torch.tensor([simulate_cubic(s, n_steps) for s in train], dtype=torch.float32, device=device)
    ho = torch.tensor([simulate_cubic(s, n_steps) for s in hold], dtype=torch.float32, device=device)
    preds: list[Any] = []
    for m_i in range(n_ens):
        torch.manual_seed(int(cfg.get("seed", 0)) + 100 + m_i)
        model = NeuralODE(dim, hidden).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
        for _ in range(epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            pred = model(tr[:, 0, :], n_steps)
            F.mse_loss(pred, tr).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(ho[:, 0, :], n_steps)[:, -1, :])
    stacked = torch.stack(preds, dim=0)
    ens_mean = stacked.mean(dim=0)
    ens_std = stacked.std(dim=0, unbiased=False)
    gold = ho[:, -1, :]
    hold_mse = _finite_mse(ens_mean, gold)
    # Frozen encoder + Bayesian last layer on t=0 -> t_end (first coordinate).
    torch.manual_seed(int(cfg.get("seed", 0)) + 7)
    enc = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh()).to(device)
    with torch.no_grad():
        phi_tr = enc(tr[:, 0, :])
        phi_te = enc(ho[:, 0, :])
        y_tr = tr[:, -1, 0]
        y_te = ho[:, -1, 0]
        b_mean, b_std = _bayes_last_layer(phi_tr, y_tr, phi_te)
        bayes_mse = float(((b_mean - y_te) ** 2).mean().cpu())
    nll = float((0.5 * (((ens_mean - gold) / ens_std.clamp(min=1e-3)) ** 2 + torch.log(ens_std.clamp(min=1e-3) ** 2)).mean()).cpu())
    return {
        "ensemble_size": n_ens,
        "ensemble_holdout_mse": hold_mse,
        "ensemble_mean_std": float(ens_std.mean().cpu()),
        "bayes_last_layer_holdout_mse": bayes_mse,
        "bayes_mean_pred_std": float(b_std.mean().cpu()),
        "ensemble_gaussian_nll": nll,
    }


def train_vit_fusion(train: list[PhaseTileSample], hold: list[PhaseTileSample], cfg: dict[str, Any], device: Any) -> dict[str, Any]:
    img_n = int(cfg["img"])
    patch = int(cfg["patch"])
    hidden = int(cfg["hidden"])
    epochs = int(cfg["epochs"])
    seq_len = len(train[0].sequence)

    def pack(samples: list[PhaseTileSample]) -> tuple[Any, Any, Any]:
        images = torch.tensor([s.image for s in samples], dtype=torch.float32, device=device)
        seqs = torch.tensor([list(s.sequence) + [0.0] * (seq_len - len(s.sequence)) for s in samples], dtype=torch.float32, device=device)
        y = torch.tensor([s.target for s in samples], dtype=torch.float32, device=device)
        return images, seqs[:, :seq_len], y

    im_tr, seq_tr, y_tr = pack(train)
    im_ho, seq_ho, y_ho = pack(hold)
    model = MultiModalFusion(img_n, patch, seq_len, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    train_mse = 0.0
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(im_tr, seq_tr)
        loss = F.mse_loss(pred, y_tr)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_mse = float(loss.detach().cpu().item())
    model.eval()
    with torch.no_grad():
        hold_mse = _finite_mse(model(im_ho, seq_ho), y_ho)
        vis_only = model.vit(im_ho)
        seq_only = model.seq(seq_ho)
        fused = torch.cat([vis_only, seq_only], dim=-1)
        fusion_rank = int(torch.linalg.matrix_rank(fused).cpu()) if fused.shape[0] >= 2 else fused.shape[-1]
    return {
        "train_mse": train_mse,
        "holdout_mse": hold_mse,
        "fusion_feature_rank": fusion_rank,
        "params": sum(p.numel() for p in model.parameters()),
        "seq_len": seq_len,
        "image_size": img_n,
    }


def run_diagnostics(cfg: dict[str, Any] | None = None, tasks: list[str] | None = None) -> dict[str, Any]:
    cfg = {**SMOKE, **(cfg or {})}
    tasks = tasks or ["baselines", "graph", "node", "uncertainty", "vit"]
    seed = int(cfg.get("seed", 0))
    _seed_all(seed)
    n_train, n_hold = int(cfg["n_train"]), int(cfg["n_hold"])
    n_steps = int(cfg["n_steps"])
    graph_tr, graph_ho = make_graph_family(n_train, n_hold, int(cfg["n_nodes"]), seed)
    ode_tr, ode_ho = make_ode_family(n_train, n_hold, seed)
    vit_tr, vit_ho = make_multimodal_family(n_train, n_hold, n_steps, int(cfg["img"]), seed)
    assert_disjoint_split(graph_tr, graph_ho)
    assert_disjoint_split(ode_tr, ode_ho)
    assert_disjoint_split(vit_tr, vit_ho)

    report: dict[str, Any] = {
        "track": "auxiliary_diagnostic",
        "official_biotwinbench_result": False,
        "clinical_advice": False,
        "wet_lab": False,
        "remote_notebook": False,
        "systems": "fictional_mathematical",
        "disclaimer": DISCLAIMER,
        "config": {k: cfg[k] for k in ("n_train", "n_hold", "n_steps", "n_nodes", "epochs", "hidden", "device", "threads")},
        "split": {
            "graph": split_ids(graph_tr, graph_ho),
            "neural_ode": split_ids(ode_tr, ode_ho),
            "multimodal": split_ids(vit_tr, vit_ho),
        },
        "tasks": {},
    }
    if "baselines" in tasks or "all" in tasks:
        report["tasks"]["simple_baselines"] = {
            "graph": graph_baseline_bundle(graph_tr, graph_ho, n_steps),
            "neural_ode": ode_baseline_bundle(ode_tr, ode_ho, n_steps),
            "multimodal": vit_baseline_bundle(vit_tr, vit_ho),
        }
    if set(tasks) & {"graph", "node", "uncertainty", "vit", "all"}:
        if not HAS_TORCH:
            report["tasks"]["pytorch"] = {"skipped": True, "reason": "torch_missing"}
            return report
        device = configure_torch(str(cfg["device"]), int(cfg["threads"]))
        report["config"]["device"] = str(device)
        if "graph" in tasks or "all" in tasks:
            report["tasks"]["graph_mpnn"] = train_mpnn(graph_tr, graph_ho, cfg, device)
        if "node" in tasks or "all" in tasks:
            report["tasks"]["neural_ode"] = train_neural_ode(ode_tr, ode_ho, cfg, device)
        if "uncertainty" in tasks or "all" in tasks:
            report["tasks"]["uncertainty"] = train_uncertainty(ode_tr, ode_ho, {**cfg, "seed": seed}, device)
        if "vit" in tasks or "all" in tasks:
            report["tasks"]["vit_multimodal"] = train_vit_fusion(vit_tr, vit_ho, cfg, device)
    report["note"] = (
        "Held-out metrics are smoke-level diagnostics on tiny synthetic systems. "
        "Do not compare them to BioTwinBench suite scores or leaderboards."
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optional PyTorch auxiliary diagnostics on fictional mathematical systems (not official BioTwinBench results)."
    )
    parser.add_argument("--task", default="all", choices=["all", "baselines", "graph", "node", "uncertainty", "vit", "smoke"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-hold", type=int, default=None)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    cfg = {**SMOKE, "seed": args.seed, "device": args.device, "threads": max(1, args.threads)}
    if args.epochs is not None:
        cfg["epochs"] = max(1, args.epochs)
    if args.n_train is not None:
        cfg["n_train"] = max(2, args.n_train)
    if args.n_hold is not None:
        cfg["n_hold"] = max(2, args.n_hold)
    if args.task == "smoke":
        cfg["epochs"] = min(int(cfg["epochs"]), 2)
        tasks = ["all"]
    else:
        tasks = [args.task]

    if args.task != "baselines" and not HAS_TORCH:
        print("PyTorch is not installed; this optional auxiliary diagnostic is skipped.", file=sys.stderr)
        return 2

    report = run_diagnostics(cfg, tasks=tasks)
    text = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text)
    if not args.quiet:
        print(DISCLAIMER)
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
