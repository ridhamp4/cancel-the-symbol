"""Scope extension: neural Kuramoto-Sivashinsky surrogate and nonlinear 2D
Navier-Stokes vorticity (solver and a small 2D CNN surrogate)."""
import argparse
import copy
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)

from solvers import KSSolver, NavierStokes2D
from models import CNN, train_model
from surrogate_experiment import torch_op, collect as _collect_burgers
from corrector import (transfer_correction, transfer_correction_2d,
                       apply_correction, apply_correction_2d)
from suite import rollout_eval, relerr, logspec_err

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets")


def _save(rows, name):
    import csv
    path = os.path.join(RES, name)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), flush=True)


# ---------------- KS neural surrogate ----------------

def ks_training_data(seed=0):
    ks = KSSolver(convection="upwind", linear="fd")
    rng = np.random.default_rng(seed)
    Xs, Ys = [], []
    for i in range(4):
        u0 = (np.cos(ks.x + 0.7 * i) +
              0.4 * np.sin(2 * ks.x + 1.1 * i) +
              0.2 * np.cos(3 * ks.x + 0.3 * i))[None, :]
        traj = ks.rollout(u0, 500, warmup=400)[:, 0, :]
        Xs.append(traj[:-1]); Ys.append(traj[1:])
    return np.concatenate(Xs), np.concatenate(Ys)


def get_ks_net(seed=0):
    path = os.path.join(NETS, f"ks_cnn_upwind_s{seed}.pt")
    net = CNN()
    if os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        X, Y = ks_training_data(seed)
        print("training KS CNN on", X.shape, flush=True)
        t = time.time()
        net = train_model("cnn", X, Y, epochs=60, seed=seed)
        torch.save(net.state_dict(), path)
        print("KS CNN trained in", round(time.time() - t), "s", flush=True)
    return net


def run_ks(rows):
    spec = KSSolver(convection="spectral", linear="spectral")
    band = (4, 32)
    ics = []
    for i in range(4):
        u0 = (np.cos(spec.x + 0.5 * i) +
              0.3 * np.sin(2 * spec.x + 0.9 * i))[None, :]
        ics.append(spec.rollout(u0, 1, warmup=400)[-1])
    ic_state = np.concatenate(ics)
    held_list = []
    for i in range(4):
        tr = spec.rollout(ics[i], 120)[:, 0, :]
        held_list.append(tr[::15])
    held = np.concatenate(held_list)[:32]
    yref = spec.step(held)
    # reference calibration states from an independent initial condition
    u0c = (np.cos(spec.x + 1.7) + 0.4 * np.sin(3 * spec.x + 0.4))[None, :]
    u = spec.rollout(u0c, 1, warmup=400)[-1]
    cal = []
    for i in range(50 * 4):
        u = spec.step(u)
        if i % 4 == 0:
            cal.append(u[0].copy())
    cal = np.array(cal)
    for seed in (0,):
        net = get_ks_net(seed)
        op = torch_op(net)
        rd = rollout_eval(op, spec.step, ic_state, 200, band)
        rows.append(dict(section="ks_scope", arch="cnn", corpus="upwind_fd", seed=seed,
                         method="none", corr_1step=relerr(op(held), yref),
                         roll200=rd["roll"], logspec=rd["logspec"], finite=rd["finite"]))
        C, coh = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0)
        corr = apply_correction(op, C)
        rd = rollout_eval(corr, spec.step, ic_state, 200, band)
        rows.append(dict(section="ks_scope", arch="cnn", corpus="upwind_fd", seed=seed,
                         method="transfer_ref", corr_1step=relerr(corr(held), yref),
                         roll200=rd["roll"], logspec=rd["logspec"], finite=rd["finite"]))
        print("KS CNN", rows[-2], rows[-1], flush=True)
    _save(rows, "review_ks_scope.csv")


# ---------------- 2D Navier-Stokes ----------------

def ns_setup(n=32, nu=0.02, dt_step=0.05, sub=10, seed=0):
    spec = NavierStokes2D(n=n, nu=nu, dt_step=dt_step, sub=sub, kind="spectral",
                          drag=0.2)
    rng = np.random.default_rng(seed)
    def ic(batch):
        w = np.zeros((batch, n, n))
        k = np.fft.fftfreq(n, d=1.0 / n)
        KX, KY = np.meshgrid(k, k, indexing="ij")
        kk = np.sqrt(KX ** 2 + KY ** 2)
        mask = (kk >= 1) & (kk <= 4)
        for b in range(batch):
            Wh = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * mask
            Wh = Wh / max(np.sqrt(np.mean(np.abs(Wh) ** 2)), 1e-12) * 0.8
            w[b] = np.real(np.fft.ifft2(Wh))
        return w
    w = ic(1)
    # spin up to the statistically steady state
    for _ in range(600):
        w = spec.step(w)
    cal = []
    for i in range(400):
        w = spec.step(w)
        if i % 4 == 0:
            cal.append(w[0].copy())
    cal = np.array(cal[:100])
    # held states from a separate initial condition, spun up independently
    wh = ic(1)
    for _ in range(600):
        wh = spec.step(wh)
    held = []
    for i in range(160):
        wh = spec.step(wh)
        if i % 5 == 0:
            held.append(wh[0].copy())
    held = np.array(held[:32])
    ics = ic(4)
    for _ in range(300):
        ics = spec.step(ics)
    return spec, cal, held, ics


def radial_spectrum(v, rmax=15):
    n = v.shape[-1]
    P = np.abs(np.fft.fft2(v, axes=(-2, -1))) ** 2
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    R = np.sqrt(KX ** 2 + KY ** 2)
    out = []
    for r0 in range(1, rmax):
        m = (R >= r0) & (R < r0 + 1)
        out.append(P[:, m].mean() if m.any() else 1e-30)
    return np.array(out)


def ns_rollout_metrics(op, ref, ic, steps=40):
    uc, ur = ic.copy(), ic.copy()
    for _ in range(steps):
        uc = op(uc); ur = ref(ur)
    fin = bool(np.all(np.isfinite(uc)))
    if not fin:
        return dict(roll=float("nan"), radial_logspec=float("nan"), finite=False)
    sr = radial_spectrum(uc); sr0 = radial_spectrum(ur)
    ls = float(np.mean(np.abs(np.log(sr + 1e-12) - np.log(sr0 + 1e-12))))
    return dict(roll=relerr(uc, ur), radial_logspec=ls, finite=True)


class CNN2D(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.c1 = nn.Conv2d(1, width, 5, padding=2, padding_mode="circular")
        self.c2 = nn.Conv2d(width, width, 5, padding=2, padding_mode="circular")
        self.c3 = nn.Conv2d(width, 1, 5, padding=2, padding_mode="circular")

    def forward(self, u):  # (B,1,n,n)
        h = torch.nn.functional.gelu(self.c1(u))
        h = torch.nn.functional.gelu(self.c2(h))
        return u + self.c3(h)


def torch_op2d(net):
    def op(u):
        with torch.no_grad():
            t = torch.tensor(np.asarray(u)[:, None], dtype=torch.float32)
            return net(t)[:, 0].numpy().astype(float)
    return op


def get_ns_net(seed=0, fd=None, spec=None, w_ic=None):
    path = os.path.join(NETS, f"ns_cnn_upwind_drag_s{seed}.pt")
    net = CNN2D()
    if os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location="cpu")); return net
    fd = fd or NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10, kind="upwind", drag=0.2)
    rng = np.random.default_rng(100 + seed)
    Xs, Ys = [], []
    n = 32
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    kk = np.sqrt(KX ** 2 + KY ** 2)
    mask = (kk >= 1) & (kk <= 4)
    for traj_i in range(3):
        Wh = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * mask
        Wh = Wh / max(np.sqrt(np.mean(np.abs(Wh) ** 2)), 1e-12) * 0.8
        w = np.real(np.fft.ifft2(Wh))[None, :, :]
        for _ in range(250):
            w = fd.step(w)
        arr = []
        for _ in range(450):
            w = fd.step(w); arr.append(w[0].copy())
        arr = np.array(arr)
        Xs.append(arr[:-1]); Ys.append(arr[1:])
    X = np.concatenate(Xs); Y = np.concatenate(Ys)
    print("training 2D CNN on", X.shape, flush=True)
    t = time.time()
    torch.manual_seed(seed)
    Xt = torch.tensor(X[:, None], dtype=torch.float32)
    Yt = torch.tensor(Y[:, None], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    n_ep = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
    bs = 32
    for ep in range(n_ep):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            xb = Xt[idx] + 0.03 * float(X.std()) * torch.randn_like(Xt[idx])
            loss = torch.mean((net(xb) - Yt[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    print("2D CNN trained in", round(time.time() - t), "s", flush=True)
    torch.save(net.state_dict(), path)
    return net


def run_ns(rows, train_surrogate=True):
    spec, cal, held, ics = ns_setup()
    yref = spec.step(held)
    for scheme in ("upwind", "centered"):
        fd = NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10, kind=scheme, drag=0.2)
        C, coh = transfer_correction_2d(fd.step, spec.step, cal,
                                        lam_rel=1e-3, cap=3.0)
        variants = {"none": fd.step, "post_transfer2d": apply_correction_2d(fd.step, C)}
        for alpha in (0.25, 0.5, 0.75):
            Ca = 1.0 + alpha * (C - 1.0)
            variants[f"post_transfer2d_a{alpha:g}"] = apply_correction_2d(fd.step, Ca)
        for mname, op in variants.items():
            rd = ns_rollout_metrics(op, spec.step, ics, 40)
            rows.append(dict(section="ns_solver", arch="fd", corpus=scheme, seed=0,
                             method=mname, corr_1step=relerr(op(held), yref),
                             roll40=rd["roll"], radial_logspec=rd["radial_logspec"],
                             finite=rd["finite"]))
            print("NS FD", rows[-1], flush=True)
    if train_surrogate:
        net = get_ns_net(0)
        op = torch_op2d(net)
        C, coh = transfer_correction_2d(op, spec.step, cal, lam_rel=1e-3, cap=3.0)
        corr = apply_correction_2d(op, C)
        variants = [("none", op), ("post_transfer2d", corr)]
        for alpha in (0.25, 0.5, 0.75):
            Ca = 1.0 + alpha * (C - 1.0)
            variants.append((f"post_transfer2d_a{alpha:g}", apply_correction_2d(op, Ca)))
        for mname, o in variants:
            rd = ns_rollout_metrics(o, spec.step, ics, 40)
            rows.append(dict(section="ns_surrogate", arch="cnn2d", corpus="upwind_fd",
                             seed=0, method=mname, corr_1step=relerr(o(held), yref),
                             roll40=rd["roll"], radial_logspec=rd["radial_logspec"],
                             finite=rd["finite"]))
            print("NS CNN", rows[-1], flush=True)
    _save(rows, "review_ns_scope.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("section", choices=["ks", "ns", "all"])
    args = ap.parse_args()
    if args.section in ("ks", "all"):
        run_ks([])
    if args.section in ("ns", "all"):
        run_ns([])
