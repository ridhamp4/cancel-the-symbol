"""Direction 2 test: blind symbol correction of neural surrogates.

Identical CNN surrogates trained on (a) spectral-solver Burgers data and
(b) upwind-solver Burgers data.  The corrector is told neither the corpus
nor the architecture: it probes each surrogate around attractor states,
probes the spectral reference around the same states, fits the gated
ensemble-Wiener diagonal correction, and applies it post-step.
Run: .venv/bin/python surrogate_experiment.py"""
import time
import numpy as np
import torch
import torch.nn as nn
from corrector import ensemble_wiener, apply_correction
from solvers import BurgersSolver

torch.set_num_threads(6)
rng = np.random.default_rng(0)
N, M_SUB, NU, WARM = 128, 15, 0.04, 1000


def collect(convection, n_ic=6, n_states=500):
    s = BurgersSolver(n=N, nu=NU, m_sub=M_SUB, convection=convection)
    pairs_x, pairs_y = [], []
    for i in range(n_ic):
        u0 = (np.sin(s.x + i) + 0.5 * np.sin(2 * s.x + 1 + i)).astype(float)[None, :]
        u0 = u0 + 0.3 * np.sin(3 * s.x + 2 * i)[None, :]
        traj = s.rollout(u0, n_states, warmup=WARM)[:, 0, :]
        pairs_x.append(traj[:-1]); pairs_y.append(traj[1:])
    return np.concatenate(pairs_x), np.concatenate(pairs_y)


class CNN(nn.Module):
    def __init__(self, width=32, layers=5):
        super().__init__()
        mods = []
        for _ in range(layers):
            mods += [nn.Conv1d(1, width, 5, padding=2, padding_mode="circular"),
                     nn.GELU()]
            if _ == 0:
                mods = mods[:1] + mods[1:]  # keep simple
        self.body = nn.ModuleList(
            nn.Conv1d(width if i else 1, width, 5, padding=2, padding_mode="circular")
            for i in range(layers))
        self.head = nn.Conv1d(width, 1, 5, padding=2, padding_mode="circular")

    def forward(self, u):  # u: (B,1,N)
        h = u
        for c in self.body:
            h = torch.nn.functional.gelu(c(h))
        return u + self.head(h)


def train_net(X, Y, epochs=60, seed=0):
    torch.manual_seed(seed)
    net = CNN()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt = torch.tensor(X[:, None, :], dtype=torch.float32)
    Yt = torch.tensor(Y[:, None, :], dtype=torch.float32)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            xb, yb = Xt[idx], Yt[idx]
            xb = xb + 0.03 * X.std() * torch.randn_like(xb)  # rollout noise (paper App. K)
            loss = torch.mean((net(xb) - yb) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net


def torch_op(net):
    def op(u):
        with torch.no_grad():
            t = torch.tensor(np.asarray(u)[:, None, :], dtype=torch.float32)
            return net(t)[:, 0, :].numpy().astype(float)
    return op


def probe_batched(op, bases, eps=1e-2):
    n = bases.shape[1]
    x = np.arange(n)
    Gs = []
    for u0 in bases:
        probes = u0[None, :] + eps * np.cos(2 * np.pi * np.outer(np.arange(1, n // 2), x) / n)
        out0 = op(u0[None, :])[0]
        outs = []
        for i in range(0, len(probes), 64):
            outs.append(op(probes[i:i + 64]))
        out = np.concatenate(outs) - out0[None, :]
        G = np.fft.rfft(out, axis=-1)[:, 1:n // 2] / (eps * n / 2)
        full = np.ones((1, n // 2 + 1), dtype=complex)
        full[0, 1:n // 2] = G[0] if False else 0  # placeholder replaced below
        row = np.ones(n // 2 + 1, dtype=complex)
        row[1:n // 2] = np.diag(G)
        Gs.append(row)
    return np.array(Gs)


def relerr(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


def rollout_stats(op, u0, ref, steps=200, hi=(16, 40)):
    uc, ur = u0.copy(), u0.copy()
    for _ in range(steps):
        uc = op(uc); ur = ref(ur)
    fin = bool(np.all(np.isfinite(uc)))
    if not fin:
        return float("nan"), float("nan"), fin
    sc = np.abs(np.fft.rfft(uc, axis=-1)).mean(0)
    sr = np.abs(np.fft.rfft(ur, axis=-1)).mean(0)
    serr = float(np.mean(np.abs(np.log(sc[hi[0]:hi[1]] + 1e-12) - np.log(sr[hi[0]:hi[1]] + 1e-12))))
    return relerr(uc, ur), serr, fin


def main():
    print("generating corpora ...", flush=True)
    Xs, Ys = collect("spectral")
    Xu, Yu = collect("upwind")
    spec = BurgersSolver(n=N, nu=NU, m_sub=M_SUB, convection="spectral")
    upw = BurgersSolver(n=N, nu=NU, m_sub=M_SUB, convection="upwind")
    # held-out spectral states (fresh IC)
    u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
    traj = spec.rollout(u0, 300, warmup=WARM)[:, 0, :]
    held, bases = traj[::15][:16], traj[::30][:10]
    y_spec = spec.step(held)
    Gs_tgt = probe_batched(spec.step, bases)
    for name, (X, Y) in [("spectral-trained", (Xs, Ys)), ("upwind-trained", (Xu, Yu))]:
        print(f"training {name} ...", flush=True)
        t0 = time.time()
        import os
        cache = f"net_{name.split('-')[0]}.pt"
        if os.path.exists(cache):
            net = CNN(); net.load_state_dict(torch.load(cache)); print("  loaded cached net")
        else:
            net = train_net(X, Y); torch.save(net.state_dict(), cache)
        print(f"  trained in {time.time()-t0:.0f}s; 1step vs spectral {relerr(torch_op(net)(held), y_spec):.3e}"
              f"  vs upwind {relerr(torch_op(net)(held), upw.step(held)):.3e}", flush=True)
        op = torch_op(net)
        Gs_meas = probe_batched(op, bases)
        ratio = [round(float(np.abs(Gs_meas[:, k]).mean() / max(np.abs(Gs_tgt[:, k]).mean(), 1e-30)), 3)
                 for k in (1, 5, 10, 20, 40)]
        print(f"  |G_surr|/|G_spec| at k=1,5,10,20,40: {ratio}")
        r0, s0, f0 = rollout_stats(op, held[:4], spec.step)
        print(f"  BASE rollout200: pointwise {r0:.3e} logspec {s0:.3f} finite={f0}")
        for lam, cap, gate, beta in [(1e-1, 2, 1e-2, 1.0), (2e-2, 1.5, 1e-1, 1.0),
                                     (1e-2, 2, 1e-1, 0.5), (1e-2, 2, 1e-1, 0.3),
                                     (5e-2, 3, 1e-1, 0.5)]:
            C = ensemble_wiener(Gs_meas, Gs_tgt, lam_rel=lam, cap=cap, smooth=3, gate_rel=gate)
            if beta != 1.0:  # fractional deconvolution: C^beta in polar form
                C = np.exp(beta * (np.log(np.abs(C) + 1e-30) + 1j * np.unwrap(np.angle(C))))
                C[0] = 1.0
            corr = apply_correction(op, C)
            r, s, fin = rollout_stats(corr, held[:4], spec.step)
            print(f"  lam={lam:g} cap={cap:g} gate={gate:g} beta={beta}: 1step {relerr(corr(held), y_spec):.3e}"
                  f"  rollout200 pointwise {r:.3e} logspec {s:.3f} finite={fin} max|C|={np.max(np.abs(C)):.2f}", flush=True)


if __name__ == "__main__":
    main()
