"""Publication-quality figures for the IJCAI paper (vector PDF, sans-serif).

Style: Arial-compatible sans-serif text (Liberation Sans), landscape plots,
round ticks, faint dashed grid, pure-black thin outlines and arrows, and a
one-row schematic with the same sans-serif type.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corrector import (transfer_correction, apply_correction,
                       probe_symbols_per_base, ensemble_wiener,
                       transfer_correction_2d, apply_correction_2d,
                       log_multiplier)
from solvers import BurgersSolver, KSSolver, AdvDiff2D
from rhs_correction_test import CorrectedBurgers
from suite import attractor_states, get_net, get_corpus
from models import op_of

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.4, "axes.labelsize": 10.4, "axes.titlesize": 10.4,
    "legend.fontsize": 9.4, "xtick.labelsize": 9.4, "ytick.labelsize": 9.4,
    "lines.linewidth": 1.7, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

PURPLE, BLUE, CORAL, TEAL, GRAY = (
    "#483e8c", "#1b76d2", "#dc8969", "#1b9e77", "#6b6b6b")
LIGHT = "#f0eef8"


def style_plot_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="both", ls="--", lw=0.5,
            color="0.80", alpha=0.85)
    ax.tick_params(which="major", length=3.2, width=0.8, pad=2.5)
    ax.tick_params(which="minor", length=2.0, width=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def spec_mean(u):
    return np.abs(np.fft.rfft(u, axis=-1)).mean(0)


def fig_method():
    """One-row schematic of the SymCancel procedure."""
    fig = plt.figure(figsize=(7.0, 1.42))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    margin, gap, y0, h = 0.010, 0.060, 0.055, 0.880
    width = (1.0 - 2 * margin - 2 * gap) / 3.0
    xs = [margin + i * (width + gap) for i in range(3)]
    for x in xs:
        ax.add_patch(Rectangle((x, y0), width, h, facecolor=LIGHT,
                               edgecolor="black", linewidth=0.9, zorder=1))
    for i in range(2):
        x0 = xs[i] + width + 0.008
        x1 = xs[i + 1] - 0.008
        ax.add_patch(FancyArrowPatch((x0, 0.495), (x1, 0.495),
                                     arrowstyle="-|>", mutation_scale=8.0,
                                     linewidth=0.9, color="black",
                                     shrinkA=0, shrinkB=0, zorder=3))

    cx = [x + width / 2.0 for x in xs]
    header_y, line_ys = 0.805, [0.575, 0.365, 0.155]
    blocks = [
        ("Pair outputs", [
            r"same states $u_b$",
            r"deployed $\mathcal{O}(u_b)$",
            r"trusted $\mathcal{R}(u_b)$",
        ]),
        ("Fit one multiplier", [
            r"per-mode complex $C(k)$",
            r"fit $\mathcal{F}[\mathcal{O}(u_b)] \rightarrow \mathcal{F}[\mathcal{R}(u_b)]$",
            "ridge + coherence gate",
        ]),
        ("Apply at deployment", [
            r"$\mathcal{F}^{-1}[C(k)\,\mathcal{F}[\mathcal{O}(u)]]$",
            "after a step",
            "or inside solver RHS",
        ]),
    ]
    for x, (head, lines) in zip(cx, blocks):
        ax.text(x, header_y, head, ha="center", va="center",
                fontsize=10.6, color="black")
        for y, line in zip(line_ys, lines):
            ax.text(x, y, line, ha="center", va="center",
                    fontsize=9.6, color="black")
    fig.savefig(os.path.join(FIG, "fig_method.pdf"))
    fig.savefig(os.path.join(FIG, "fig_method.png"))
    plt.close(fig)


def fig_spectra():
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
    warm = spec.rollout(u0, 1, warmup=800)[-1]
    fd = BurgersSolver(n=n, nu=nu, convection="upwind")
    # Reference-attractor calibration states from a disjoint initial condition.
    u0c = (np.sin(spec.x + 107) + 0.5 * np.sin(2 * spec.x + 3 + 107))[None, :]
    trc = spec.rollout(u0c, 400, warmup=800)[:, 0, :]
    cal = trc[100:300:4][:50]
    C, _ = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
    A = log_multiplier(C, 1.5e-3 * 15)
    rhs = CorrectedBurgers(n=n, nu=nu, convection="upwind", A=A)

    def roll(op, u, steps=200):
        v = u.copy()
        for _ in range(steps):
            v = op(v)
        return v

    styles = [
        ("spectral reference", BLUE, "-", 1.8),
        ("upwind FD", CORAL, "--", 1.6),
        ("FD + post-step", PURPLE, "-.", 1.6),
        ("FD + RHS", TEAL, ":", 1.8),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.38))

    # (a) Concrete Burgers solution profile after 200 macro-steps.
    modes_a = np.arange(n // 2 + 1)
    xpos = spec.x / (2.0 * np.pi)
    ops = [
        (spec.step, "spectral reference", BLUE, "-", 1.8),
        (fd.step, "upwind FD", CORAL, "--", 1.6),
        (apply_correction(fd.step, C), "FD + post-step", PURPLE, "-.", 1.6),
        (rhs.step, "FD + RHS", TEAL, ":", 1.8),
    ]
    final_u, mean_spec = {}, {}
    for op, name, col, ls, lw in ops:
        u_final = roll(op, warm)
        final_u[name] = u_final
        mean_spec[name] = spec_mean(u_final)
    u_ref = final_u["spectral reference"]
    for name, col, ls, lw in [
        ("upwind FD", CORAL, "--", 1.6),
        ("FD + post-step", PURPLE, "-.", 1.6),
        ("FD + RHS", TEAL, ":", 1.8),
    ]:
        axes[0].plot(xpos, (final_u[name] - u_ref)[0], ls, color=col, lw=lw)
    axes[0].axhline(0.0, color=GRAY, lw=0.7, ls="--", zorder=0)
    axes[0].set_xlim(0, 1)
    axes[0].set_xticks([0.0, 0.5, 1.0])
    axes[0].set_xlabel("Position $x/2\\pi$")
    axes[0].set_ylabel("Error $u-u_{\\mathrm{ref}}$")
    axes[0].set_title("(a) Burgers error, rollout 200")

    # (b) Mean amplitude spectrum of the same Burgers rollouts.
    for name, col, ls, lw in styles:
        axes[1].plot(modes_a, mean_spec[name] + 1e-14,
                     ls, color=col, lw=lw)
    axes[1].set_yscale("log")
    axes[1].set_xlim(1, 64)
    axes[1].set_xticks([16, 32, 48, 64])
    axes[1].set_ylim(1e-14, 100)
    axes[1].set_yticks(10.0 ** np.arange(1, -15, -2))
    axes[1].set_xlabel("Fourier mode $k$")
    axes[1].set_ylabel("Mean amplitude $|\\hat{u}_k|$")
    axes[1].set_title("(b) Burgers spectrum")

    # (c) 2D advection-diffusion radial spectra (upwind FD vs spectral ref).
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
    C2, _ = transfer_correction_2d(fd2.step, spec2.step, cal2,
                                   lam_rel=1e-3, cap=3.0)
    corr2 = apply_correction_2d(fd2.step, C2)
    kk = np.fft.fftfreq(n2) * n2
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    R = np.sqrt(KX ** 2 + KY ** 2)

    def radial(v):
        P = np.abs(np.fft.fft2(v, axes=(-2, -1))) ** 2
        return np.array([P[:, (R >= r0) & (R < r0 + 1)].mean()
                         for r0 in range(1, 30)])

    def roll2(op):
        v = held2[:4].copy()
        for _ in range(20):
            v = op(v)
        return v

    rr = np.arange(1, 30)
    for name, op, col, ls, lw in [
        ("spectral reference", spec2.step, BLUE, "-", 1.8),
        ("upwind FD", fd2.step, CORAL, "--", 1.6),
        ("FD + post-step", corr2, PURPLE, "-.", 1.6),
    ]:
        axes[2].plot(rr, radial(roll2(op)), ls, color=col, lw=lw)
    axes[2].set_yscale("log")
    axes[2].set_xlim(1, 29)
    axes[2].set_xticks([5, 10, 15, 20, 25])
    axes[2].set_ylim(1e-8, 1e4)
    axes[2].set_yticks(10.0 ** np.arange(4, -9, -2))
    axes[2].set_xlabel("Radial mode $r$")
    axes[2].set_ylabel("Mean power $|\\hat{u}_k|^2$")
    axes[2].set_title("(c) 2D spectrum, rollout 20")

    for ax in axes:
        style_plot_axes(ax)
    handles = [Line2D([0], [0], color=col, ls=ls, lw=lw, label=name)
               for name, col, ls, lw in styles]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.035), handlelength=2.5,
               columnspacing=1.5, handletextpad=0.6)
    fig.subplots_adjust(wspace=0.44, bottom=0.30)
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

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)
    bases = held[::3][:10]
    for ax, kind, tag in zip(axes, ["cnn", "fno"], ["(a)", "(b)"]):
        net = get_net(kind, "upwind", 0)
        op = op_of(net)
        # Reference-attractor calibration states, disjoint from held states.
        u = ic_state[:1].copy()
        for _ in range(800):
            u = spec.step(u)
        cal = []
        for i in range(200):
            u = spec.step(u)
            if i % 4 == 0:
                cal.append(u[0].copy())
        cal = np.array(cal)
        C, _ = transfer_correction(op, spec.step, cal[:50],
                                   lam_rel=1e-3, cap=3.0)
        Gs_m = probe_batch(op, bases)
        Gs_t = probe_batch(spec.step, bases)
        Cp = ensemble_wiener(Gs_m, Gs_t, lam_rel=1e-2, cap=2.0,
                             smooth=3, gate_rel=1e-1)
        k = np.arange(1, 49)
        ax.axhline(1.0, color=GRAY, lw=0.8, ls="--", zorder=0)
        ax.axhline(2.0, color="0.82", lw=0.8, ls=":", zorder=0)
        ax.plot(k, np.abs(C[k]), color=PURPLE, lw=1.9,
                label="SymCancel transfer fit")
        ax.plot(k, np.abs(Cp[k]), color=CORAL, lw=1.7, ls="--",
                label="Jacobian-probe fit")
        ax.set_xlim(1, 48)
        ax.set_xticks([10, 20, 30, 40])
        ax.set_ylim(0, 2.2)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xlabel("Fourier mode $k$")
        ax.set_title(f"{tag} {kind.upper()} trained on upwind")
        if kind == "cnn":
            ax.set_ylabel("Correction magnitude $|C(k)|$")
            ax.legend(frameon=False, loc="lower left", handlelength=2.5,
                      borderaxespad=0.3, labelspacing=0.35)
    for ax in axes:
        style_plot_axes(ax)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(os.path.join(FIG, "fig_probe_transfer.pdf"))
    fig.savefig(os.path.join(FIG, "fig_probe_transfer.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_method()
    fig_spectra()
    fig_probe_vs_transfer()
    print("wrote paper figures to", FIG)
