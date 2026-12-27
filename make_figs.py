"""Figures for the paper, from results/*.csv + a fresh spectra computation."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from corrector import transfer_correction, apply_correction
from solvers import BurgersSolver, KSSolver
from rhs_correction_test import CorrectedBurgers
from suite import attractor_states

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figs")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def spec_mean(u):
    return np.abs(np.fft.rfft(u, axis=-1)).mean(0)


# ---- Fig 1: rollout spectra Burgers + KS ----
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
spec = BurgersSolver(n=128, nu=0.04, convection="spectral")
u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
warm = spec.rollout(u0, 1, warmup=800)[-1]
fd = BurgersSolver(n=128, nu=0.04, convection="upwind")
cal = attractor_states(fd.step, warm, 400, 50, stride=4)
C, _ = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
A = np.log(C) / (1.5e-3 * 15)
rhs = CorrectedBurgers(n=128, nu=0.04, convection="upwind", A=A)
def roll(op, u, steps=200):
    v = u.copy()
    for _ in range(steps): v = op(v)
    return v
ic = warm
for name, op, ls in [("spectral ref", spec.step, "-"), ("upwind FD", fd.step, "--"),
                     ("FD + post", apply_correction(fd.step, C), "-."),
                     ("FD + RHS", rhs.step, ":")]:
    axes[0].loglog(spec_mean(roll(op, ic)) + 1e-14, ls, label=name)
axes[0].set_xlabel("mode k"); axes[0].set_ylabel("|u_hat(k)|"); axes[0].set_title("Forced Burgers (nu=0.04), rollout 200")
axes[0].legend(fontsize=8); axes[0].set_xlim(1, 64)

ks = KSSolver(convection="spectral", linear="spectral")
u0k = np.cos(ks.x)[None, :]
warmk = ks.rollout(u0k, 1, warmup=400)[-1]
xf = KSSolver(convection="centered", linear="fd")
calk = attractor_states(xf.step, warmk, 200, 50, stride=4)
Ck, _ = transfer_correction(xf.step, ks.step, calk, lam_rel=1e-3, cap=3.0)
for name, op, ls in [("spectral ref", ks.step, "-"), ("centered FD", xf.step, "--"),
                     ("FD + post", apply_correction(xf.step, Ck), "-.")]:
    axes[1].loglog(spec_mean(roll(op, warmk, 400)) + 1e-14, ls, label=name)
axes[1].set_xlabel("mode k"); axes[1].set_ylabel("|u_hat(k)|"); axes[1].set_title("Kuramoto-Sivashinsky, rollout 400")
axes[1].legend(fontsize=8); axes[1].set_xlim(1, 64)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "spectra.png")); plt.close(fig)

# ---- Fig 2: |C(k)| ----
fig, ax = plt.subplots(figsize=(6, 3.2))
k = np.arange(len(C))
ax.semilogy(k, np.abs(C), label="Burgers upwind FD (transfer)")
ax.semilogy(k, np.abs(Ck), label="KS centered FD (transfer)")
ax.set_xlabel("mode k"); ax.set_ylabel("|C(k)|"); ax.set_title("Fitted correction spectra")
ax.legend(fontsize=8); ax.set_xlim(0, 64)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "correction_spectra.png")); plt.close(fig)

# ---- Fig 3: surrogate rollout improvement bars ----
p = os.path.join(RES, "surrogates.csv")
if os.path.exists(p):
    df = pd.read_csv(p)
    piv = df.pivot_table(index=["arch", "corpus", "seed"], columns="method", values="roll200")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, arch in zip(axes, ["cnn", "fno"]):
        labels, vals, vals_e = [], [], []
        for corpus in ["spectral", "upwind", "centered"]:
            sub = piv.xs((arch, corpus), level=(0, 1)) if arch in piv.index.get_level_values(0) else None
            if sub is None: continue
            for m in ["transfer_op_rollout", "transfer_ref", "probe_post", "finetune25_exact"]:
                if m not in sub: continue
                r = sub[m].dropna(); r = r[np.isfinite(r)]
                b = sub["none"].loc[r.index] if "none" in sub else None
                if len(r) and b is not None and np.all(r > 0):
                    labels.append(f"{corpus[:4]}\n{m.replace('transfer_','tr_')[:9]}")
                    vals.append(float(np.median(b / r))); vals_e.append(0.0)
        if vals:
            ax.bar(range(len(vals)), vals)
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set_title(f"{arch.upper()} rollout improvement (x vs none)")
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=6, rotation=45)
            ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "surrogate_improvement.png")); plt.close(fig)

# ---- Fig 4: cost Pareto ----
p = os.path.join(RES, "cost.csv")
if os.path.exists(p):
    df = pd.read_csv(p)
    df = df.dropna(subset=["err50_vs256"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name, g in df.groupby("config"):
        ax.scatter(g.ms_per_macrostep_batch16, g.err50_vs256, s=60, label=name)
        ax.annotate(name, (g.ms_per_macrostep_batch16.iloc[0], g.err50_vs256.iloc[0]), fontsize=6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("ms per macro-step (batch 16, wall-clock)")
    ax.set_ylabel("rollout-50 rel. error vs spectral N=256")
    ax.set_title("Accuracy vs cost (Burgers, nu=0.04)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cost_pareto.png")); plt.close(fig)
print("figs:", os.listdir(FIG))
