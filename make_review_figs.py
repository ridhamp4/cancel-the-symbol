"""Reviewer-revision figures (vector PDF, sans-serif): phase dispersion,
coherence validation, and expanded-scope diagnostics."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figs")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.0, "axes.labelsize": 9.8, "axes.titlesize": 10.0,
    "legend.fontsize": 8.6, "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "lines.linewidth": 1.6, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

PURPLE, BLUE, CORAL, TEAL, GRAY = (
    "#483e8c", "#1b76d2", "#dc8969", "#1b9e77", "#6b6b6b")


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", ls="--", lw=0.45, color="0.82", alpha=0.8)
    ax.tick_params(length=3.0, width=0.8, pad=2.5)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def fig_phase():
    df = pd.read_csv(os.path.join(RES, "phase.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.30))
    colors = {"upwind_fd": CORAL, "centered_fd": BLUE,
              "cn": PURPLE, "lax_wendroff": TEAL}
    names = {"upwind_fd": "upwind FD", "centered_fd": "centered FD",
             "cn": "Crank--Nicolson", "lax_wendroff": "Lax--Wendroff"}
    ax = axes[0]
    lin = df[df.kind == "linear"]
    for sch, g in lin.groupby("scheme"):
        g = g.sort_values("k")
        c = colors[sch]
        ax.plot(g.k, g.expected_phase, "-", color=c, lw=1.5,
                label=names[sch])
        ax.plot(g.k[::3], g.fitted_phase[::3], "o", color=c, ms=3.0,
                mfc="white", mew=0.9)
        ax.plot(g.k[1::4], g.transfer_phase[1::4], "+", color=c, ms=3.2)
    ax.set_xlim(1, 63)
    ax.set_xticks([16, 32, 48, 63])
    ax.set_xlabel("Fourier mode $k$")
    ax.set_ylabel("Correction phase $\\phi(k)$ (rad)")
    ax.set_title("(a) Linear schemes: analytic vs fitted")
    ax.annotate("lines: expected dispersion\ncircles: probe fit\nplus: transfer fit\n"
                "max error $2.1\\times10^{-14}$",
                xy=(0.03, 0.06), xycoords="axes fraction",
                fontsize=7.6, va="bottom")
    handles = [Line2D([0], [0], color=colors[s], lw=1.5, label=names[s])
               for s in ("upwind_fd", "centered_fd", "cn", "lax_wendroff")]
    ax.legend(handles=handles, loc="upper right", frameon=False,
              handlelength=1.8, borderaxespad=0.2, labelspacing=0.25,
              fontsize=7.5)

    ax = axes[1]
    burg = df[df.kind == "burgers"]
    bcolors = {"fd_upwind": CORAL, "fd_centered": BLUE,
               "cnn_upwind_s0": PURPLE, "fno_upwind_s0": TEAL}
    bnames = {"fd_upwind": "FD upwind", "fd_centered": "FD centered",
              "cnn_upwind_s0": "CNN upwind", "fno_upwind_s0": "FNO upwind"}
    for sch, g in burg.groupby("scheme"):
        g = g[(g.k <= 40) & (g.abs_C > 1e-8)].sort_values("k")
        c = bcolors[sch]
        ax.plot(g.k, g.fitted_phase, "-o", color=c, lw=1.3, ms=2.0,
                label=bnames[sch])
    ax.axhline(0.0, color=GRAY, lw=0.7, ls="--", zorder=0)
    ax.set_xlim(1, 40)
    ax.set_xticks([4, 12, 20, 28, 36])
    ax.set_xlabel("Fourier mode $k$")
    ax.set_ylabel("Fitted transfer phase $\\phi(k)$ (rad)")
    ax.set_title("(b) Nonlinear Burgers: fitted phase")
    ax.legend(loc="lower left", frameon=False, ncol=2,
              handlelength=1.6, columnspacing=0.9, borderaxespad=0.2,
              labelspacing=0.2, fontsize=7.4)
    for a in axes:
        style(a)
    fig.subplots_adjust(wspace=0.34)
    fig.savefig(os.path.join(FIG, "fig_phase.pdf"))
    fig.savefig(os.path.join(FIG, "fig_phase.png"))
    plt.close(fig)


def fig_coherence():
    sc = pd.read_csv(os.path.join(RES, "coherence_validation_scatter.csv"))
    conds = ["noisy_0.05", "noisy_0.1"]
    labels = ["noise 0.05", "noise 0.10"]
    colors = [BLUE, CORAL]
    bins = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0001]
    binlabels = ["<0.5", "0.5-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.99", ">0.99"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25))
    width = 0.36
    xs = np.arange(len(bins) - 1)
    for ci, (cond, lab, col) in enumerate(zip(conds, labels, colors)):
        g = sc[(sc.condition == cond) & sc.active_cal & sc.active_held].copy()
        g = g[g.base_err_ref > 0.01]
        g["bin"] = pd.cut(g.rho_cal, bins, include_lowest=True)
        imp, ratio, ns = [], [], []
        for b in g["bin"].cat.categories:
            h = g[g["bin"] == b]
            imp.append(100 * h.improved.mean() if len(h) else np.nan)
            ratio.append(h.residual_ratio.median() if len(h) else np.nan)
            ns.append(len(h))
        axes[0].bar(xs + (ci - 0.5) * width, imp, width, color=col,
                    label=lab, edgecolor="none")
        axes[1].plot(xs, ratio, "-o", color=col, ms=3.4, lw=1.4, label=lab)
        for x, n in zip(xs, ns):
            if ci == 0 and n:
                axes[0].text(x - 0.18, 4, str(n), ha="center", va="bottom",
                             fontsize=6.8, color="0.35")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(binlabels, rotation=18)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Modes improved (%)")
    axes[0].set_xlabel("Calibration coherence $\\rho_{\\mathrm{cal}}$")
    axes[0].set_title("(a) Improvement rate on held states")
    axes[0].legend(frameon=False, loc="upper left", borderaxespad=0.2)
    axes[0].text(0.03, 0.06, "clean: $\\rho_{\\mathrm{cal}}=1$ for all active modes;\n"
                 "100% improved (not shown)", transform=axes[0].transAxes,
                 fontsize=7.1, va="bottom")
    axes[1].axhline(1.0, color=GRAY, lw=0.7, ls="--", zorder=0)
    axes[1].set_yscale("log")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(binlabels, rotation=18)
    axes[1].set_ylabel("Median residual ratio")
    axes[1].set_xlabel("Calibration coherence $\\rho_{\\mathrm{cal}}$")
    axes[1].set_title("(b) Held-out residual / baseline")
    axes[1].legend(frameon=False, loc="upper right", borderaxespad=0.2)
    for a in axes:
        style(a)
    fig.subplots_adjust(wspace=0.34)
    fig.savefig(os.path.join(FIG, "fig_coherence.pdf"))
    fig.savefig(os.path.join(FIG, "fig_coherence.png"))
    plt.close(fig)


def fig_scope():
    ks = pd.read_csv(os.path.join(RES, "review_ks_bands.csv"))
    ns = pd.read_csv(os.path.join(RES, "review_ns_scope.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.28))
    ax = axes[0]
    bands = ["[1,8)", "[4,16)", "[4,32)", "[16,32)"]
    labels = ["1-7", "4-15", "4-31", "16-31"]
    vals0 = [ks[(ks.method == "none") & (ks.band == b)].logspec.iloc[0] for b in bands]
    vals1 = [ks[(ks.method == "transfer_ref") & (ks.band == b)].logspec.iloc[0] for b in bands]
    x = np.arange(len(bands)); w = 0.36
    ax.bar(x - w / 2, vals0, w, color=CORAL, label="uncorrected")
    ax.bar(x + w / 2, vals1, w, color=PURPLE, label="SymCancel")
    for xi, a, b in zip(x, vals0, vals1):
        ax.text(xi, max(a, b) * 1.12 + 0.15, f"{b/a:.2f}×", ha="center",
                va="bottom", fontsize=7.2, color="0.25")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 40)
    ax.set_xlabel("Spectral band (mode index)")
    ax.set_ylabel("Log-spectrum error")
    ax.set_title("(a) KS neural surrogate (200-step rollout)")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.5,
              columnspacing=0.8, borderaxespad=0.2)

    ax = axes[1]
    cases = [("ns_solver", "fd", "upwind"), ("ns_solver", "fd", "centered"),
             ("ns_surrogate", "cnn2d", "upwind_fd")]
    clabels = ["FD upwind", "FD centered", "CNN$_2$D upwind"]
    methods = [("none", CORAL), ("post_transfer2d", PURPLE),
               ("post_transfer2d_a0.25", TEAL)]
    mnames = ["none", "full post", "$\\alpha=0.25$"]
    x = np.arange(len(cases)); w = 0.26
    for mi, (m, col) in enumerate(methods):
        vals = []
        for sec, arch, cor in cases:
            r = ns[(ns.section == sec) & (ns.arch == arch) & (ns.corpus == cor)
                   & (ns.method == m)]
            vals.append(float(r.roll40.iloc[0]))
        ax.bar(x + (mi - 1) * w, vals, w, color=col, label=mnames[mi])
    ax.set_xticks(x)
    ax.set_xticklabels(clabels)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 3e7)
    ax.set_ylabel("40-step rollout relative error")
    ax.set_title("(b) 2D nonlinear Navier--Stokes")
    ax.legend(frameon=False, loc="upper left", ncol=3, handlelength=1.4,
              columnspacing=0.7, borderaxespad=0.2, fontsize=7.6)
    for a in axes:
        style(a)
    fig.subplots_adjust(wspace=0.34)
    fig.savefig(os.path.join(FIG, "fig_scope.pdf"))
    fig.savefig(os.path.join(FIG, "fig_scope.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_phase()
    fig_coherence()
    fig_scope()
    print("wrote review figures to", FIG)
