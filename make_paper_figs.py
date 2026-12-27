"""Publication-quality figures for the IJCAI paper (300 dpi)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corrector import (transfer_correction, apply_correction,
                       probe_symbols_per_base, ensemble_wiener,
                       transfer_correction_2d, apply_correction_2d)
from solvers import BurgersSolver, KSSolver, AdvDiff2D
from rhs_correction_test import CorrectedBurgers
from suite import attractor_states, get_net, get_corpus
from models import op_of

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figs")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "lines.linewidth": 1.3, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6A3D9A", "#555555")


def spec_mean(u):
    return np.abs(np.fft.rfft(u, axis=-1)).mean(0)


def fig_spectra():
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
    warm = spec.rollout(u0, 1, warmup=800)[-1]
    fd = BurgersSolver(n=n, nu=nu, convection="upwind")
    cal = attractor_states(fd.step, warm, 400, 50, stride=4)
    C, _ = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
    A = np.log(C) / (1.5e-3 * 15)
    rhs = CorrectedBurgers(n=n, nu=nu, convection="upwind", A=A)

    def roll(op, u, steps=200):
        v = u.copy()
        for _ in range(steps):
            v = op(v)
        return v

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    for name, op, col, ls in [
        ("spectral reference", spec.step, BLUE, "-"),
        ("upwind FD", fd.step, ORANGE, "--"),
        ("FD + post-step", apply_correction(fd.step, C), GREEN, "-."),
        ("FD + RHS", rhs.step, RED, ":"),
    ]:
        axes[0].loglog(spec_mean(roll(op, warm)) + 1e-14, ls, color=col, label=name)
    axes[0].set_xlim(1, 64)
    axes[0].set_ylim(1e-14, 100)
    axes[0].set_xlabel("Fourier mode $k$")
    axes[0].set_ylabel("mean amplitude $|\\hat{u}_k|$")
    axes[0].set_title("(a) Forced Burgers ($\\nu=0.04$), rollout 200")
    axes[0].legend(frameon=False, loc="lower left", handlelength=2.6)

    # (b) 2D advection-diffusion radial spectra (upwind FD vs spectral ref)
    n2 = 64
    spec2 = AdvDiff2D(n=n2, kind="spectral")
    rng = np.random.default_rng(3)

    def rand_states(B):
        u = rng.normal(size=(B, n2, n2))
        Uh = np.fft.fft2(u, axes=(-2, -1))
        kx = np.fft.fftfreq(n2) * n2
        KX, KY = np.meshgrid(kx, kx, indexing="ij")
        filt = np.exp(-(KX ** 2 + KY ** 2) / 80.0)
        return np.real(np.fft.ifft2(Uh * filt, axes=(-2, -1)))

    cal2 = rand_states(200)
    held2 = rand_states(32)
    fd2 = AdvDiff2D(n=n2, kind="upwind")
    C2, _ = transfer_correction_2d(fd2.step, spec2.step, cal2, lam_rel=1e-3, cap=3.0)
    corr2 = apply_correction_2d(fd2.step, C2)
    kk = np.fft.fftfreq(n2) * n2
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    R = np.sqrt(KX ** 2 + KY ** 2)

    def radial(v):
        P = np.abs(np.fft.fft2(v, axes=(-2, -1))) ** 2
        return np.array([P[:, (R >= r0) & (R < r0 + 1)].mean() for r0 in range(1, 30)])

    def roll2(op):
        v = held2[:4].copy()
        for _ in range(20):
            v = op(v)
        return v

    rr = np.arange(1, 30)
    for name, op, col, ls in [
        ("spectral reference", spec2.step, BLUE, "-"),
        ("upwind FD", fd2.step, ORANGE, "--"),
        ("FD + post-step", corr2, GREEN, "-."),
    ]:
        axes[1].loglog(rr, radial(roll2(op)), ls, color=col, label=name)
    axes[1].set_xlim(1, 29)
    axes[1].set_ylim(1e-8, 1e4)
    axes[1].set_xlabel("radial Fourier mode $r$")
    axes[1].set_ylabel("mean power $|\\hat{u}_k|^2$")
    axes[1].set_title("(b) 2D advection–diffusion, rollout 20")
    axes[1].legend(frameon=False, loc="lower left", handlelength=2.6)
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(os.path.join(FIG, "fig_spectra.pdf"))
    fig.savefig(os.path.join(FIG, "fig_spectra.png"))
    plt.close(fig)


def fig_probe_vs_transfer():
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    held_ics = [(np.sin(spec.x + 7 + s) + 0.5 * np.sin(2 * spec.x + 3 + s))[None, :]
                for s in range(4)]
    held = []
    for s in range(4):
        tr = spec.rollout(held_ics[s], 120, warmup=800)[:, 0, :]
        held.append(tr[::20])
    held = np.concatenate(held)[:32]
    ic_state = np.concatenate(
        [spec.rollout(held_ics[s], 1, warmup=800)[-1] for s in range(4)])
    x = np.arange(n)
    modes = np.arange(1, n // 2)
    basis = np.cos(2 * np.pi * np.outer(modes, x) / n)

    def probe_batch(op, bases, eps=1e-2):
        out = np.ones((len(bases), n // 2 + 1), dtype=complex)
        for bi, u0 in enumerate(bases):
            probes = u0[None, :] + eps * basis
            d = op(probes) - op(u0[None, :])
            G = np.fft.rfft(d, axis=-1)[:, 1:n // 2] / (eps * n / 2)
            out[bi, 1:n // 2] = np.diag(G)
        return out

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
    bases = held[::3][:10]
    for ax, kind, tag in zip(axes, ["cnn", "fno"], ["(a)", "(b)"]):
        net = get_net(kind, "upwind", 0)
        op = op_of(net)
        u = ic_state[:1].copy()
        for _ in range(50):
            u = op(u)
        cal = []
        for i in range(200):
            u = op(u)
            if i % 4 == 0:
                cal.append(u[0].copy())
        cal = np.array(cal)
        C, _ = transfer_correction(op, spec.step, cal[:50], lam_rel=1e-3, cap=3.0)
        Gs_m = probe_batch(op, bases)
        Gs_t = probe_batch(spec.step, bases)
        Cp = ensemble_wiener(Gs_m, Gs_t, lam_rel=1e-2, cap=2.0, smooth=3, gate_rel=1e-1)
        k = np.arange(1, 49)
        ax.axhline(1.0, color=GRAY, lw=0.7, ls="-", zorder=0)
        ax.plot(k, np.abs(C[k]), color=BLUE, label="SymCancel transfer fit")
        ax.plot(k, np.abs(Cp[k]), color=ORANGE, ls="--", label="Jacobian-probe fit")
        ax.set_xlim(1, 48)
        ax.set_ylim(0.4, 2.15)
        ax.set_xlabel("Fourier mode $k$")
        ax.set_title(f"{tag} {kind.upper()} trained on upwind data")
        if kind == "cnn":
            ax.set_ylabel("correction magnitude $|C(k)|$")
    axes[0].legend(frameon=False, loc="lower left", handlelength=2.6)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(os.path.join(FIG, "fig_probe_transfer.pdf"))
    fig.savefig(os.path.join(FIG, "fig_probe_transfer.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_spectra()
    fig_probe_vs_transfer()
    print("wrote paper figures to", FIG)
