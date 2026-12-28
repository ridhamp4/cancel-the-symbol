"""Combined revision figures (vector PDF, sans-serif)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figs")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
plt.rcParams.update({
    "font.size": 9.4, "axes.labelsize": 9.0, "axes.titlesize": 9.2,
    "legend.fontsize": 7.8, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
    "lines.linewidth": 1.4, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
PURPLE, BLUE, CORAL, TEAL, GRAY = "#483e8c", "#1b76d2", "#dc8969", "#1b9e77", "#6b6b6b"


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", ls="--", lw=0.4, color="0.84", alpha=0.8)
    ax.tick_params(length=2.6, width=0.75, pad=2.0)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def phase_coherence():
    ph = pd.read_csv(os.path.join(RES, "phase.csv"))
    sc = pd.read_csv(os.path.join(RES, "coherence_validation_scatter.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.30))
    colors = {"upwind_fd": CORAL, "centered_fd": BLUE, "cn": PURPLE, "lax_wendroff": TEAL}
    names = {"upwind_fd": "upwind FD", "centered_fd": "centered FD",
             "cn": "Crank--Nicolson", "lax_wendroff": "Lax--Wendroff"}
    ax = axes[0, 0]
    lin = ph[ph.kind == "linear"]
    for sch, g in lin.groupby("scheme"):
        g = g.sort_values("k")
        c = colors[sch]
        ax.plot(g.k, g.expected_phase, "-", color=c, lw=1.4)
        ax.plot(g.k[::3], g.fitted_phase[::3], "o", color=c, ms=2.6, mfc="white", mew=0.8)
        ax.plot(g.k[1::4], g.transfer_phase[1::4], "+", color=c, ms=2.8)
    ax.set_xlim(1, 63); ax.set_xticks([16, 32, 48, 63])
    ax.set_xlabel("Fourier mode $k$"); ax.set_ylabel("Correction phase $\\phi(k)$ (rad)")
    ax.set_title("(a) Linear schemes: analytic vs fitted")
    handles = [Line2D([0], [0], color=colors[s], lw=1.4, label=names[s])
               for s in ("upwind_fd", "centered_fd", "cn", "lax_wendroff")]
    ax.legend(handles=handles, loc="lower left", frameon=False,
              handlelength=1.4, borderaxespad=0.15, labelspacing=0.15,
              fontsize=6.3)

    ax = axes[0, 1]
    burg = ph[ph.kind == "burgers"]
    bcolors = {"fd_upwind": CORAL, "fd_centered": BLUE,
               "cnn_upwind_s0": PURPLE, "fno_upwind_s0": TEAL}
    bnames = {"fd_upwind": "FD upwind", "fd_centered": "FD centered",
              "cnn_upwind_s0": "CNN upwind", "fno_upwind_s0": "FNO upwind"}
    for sch, g in burg.groupby("scheme"):
        g = g[(g.k <= 40) & (g.abs_C > 1e-8)].sort_values("k")
        c = bcolors[sch]
        ax.plot(g.k, g.fitted_phase, "-o", color=c, lw=1.2, ms=1.8, label=bnames[sch])
    ax.axhline(0.0, color=GRAY, lw=0.6, ls="--", zorder=0)
    ax.set_xlim(1, 40); ax.set_xticks([4, 12, 20, 28, 36])
    ax.set_xlabel("Fourier mode $k$"); ax.set_ylabel("Fitted phase $\\phi(k)$ (rad)")
    ax.set_title("(b) Nonlinear Burgers: fitted phase")
    ax.set_ylim(-0.075, 0.085)
    ax.legend(loc="upper center", frameon=True, facecolor="white",
              framealpha=0.88, edgecolor="none", ncol=2, handlelength=1.3,
              columnspacing=0.6, borderaxespad=0.12, labelspacing=0.15, fontsize=6.2)

    bins = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0001]
    binlabels = ["<0.5", "0.5-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.99", ">0.99"]
    xs = np.arange(len(bins) - 1)
    width = 0.36
    for ci, (cond, lab, col) in enumerate([("noisy_0.05", "noise 0.05", BLUE),
                                           ("noisy_0.1", "noise 0.10", CORAL)]):
        g = sc[(sc.condition == cond) & sc.active_cal & sc.active_held].copy()
        g = g[g.base_err_ref > 0.01]
        g["bin"] = pd.cut(g.rho_cal, bins, include_lowest=True)
        imp, ratio, ns = [], [], []
        for b in g["bin"].cat.categories:
            h = g[g["bin"] == b]
            imp.append(100 * h.improved.mean() if len(h) else np.nan)
            ratio.append(h.residual_ratio.median() if len(h) else np.nan)
            ns.append(len(h))
        axes[1, 0].bar(xs + (ci - 0.5) * width, imp, width, color=col,
                       label=lab, edgecolor="none")
        axes[1, 1].plot(xs, ratio, "-o", color=col, ms=2.8, lw=1.3, label=lab)
        for x, n in zip(xs, ns):
            if ci == 0 and n:
                axes[1, 0].text(x - 0.18, 4, str(n), ha="center", va="bottom",
                                fontsize=6.2, color="0.35")
    axes[1, 0].set_xticks(xs); axes[1, 0].set_xticklabels(binlabels, rotation=16)
    axes[1, 0].set_ylim(0, 112); axes[1, 0].set_ylabel("Modes improved (%)")
    axes[1, 0].set_xlabel("Calibration coherence $\\rho_{\\mathrm{cal}}$")
    axes[1, 0].set_title("(c) Held-out improvement rate")
    axes[1, 0].legend(frameon=False, loc="upper left", borderaxespad=0.15, fontsize=7.2)
    axes[1, 1].axhline(1.0, color=GRAY, lw=0.6, ls="--", zorder=0)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xticks(xs); axes[1, 1].set_xticklabels(binlabels, rotation=16)
    axes[1, 1].set_ylabel("Median residual ratio")
    axes[1, 1].set_xlabel("Calibration coherence $\\rho_{\\mathrm{cal}}$")
    axes[1, 1].set_title("(d) Held-out residual / baseline")
    axes[1, 1].legend(frameon=False, loc="upper right", borderaxespad=0.15, fontsize=7.2)
    for a in axes.flat:
        style(a)
    fig.subplots_adjust(wspace=0.31, hspace=0.58)
    fig.savefig(os.path.join(FIG, "fig_phase_coherence.pdf"))
    fig.savefig(os.path.join(FIG, "fig_phase_coherence.png"))
    plt.close(fig)


def scope_diag():
    ks = pd.read_csv(os.path.join(RES, "review_ks_bands.csv"))
    ns = pd.read_csv(os.path.join(RES, "review_ns_scope.csv"))
    ts = pd.read_csv(os.path.join(RES, "diagnostics_timeseries.csv"))
    st = pd.read_csv(os.path.join(RES, "diagnostics_stats.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.30))

    ax = axes[0, 0]
    bands = ["[1,8)", "[4,16)", "[4,32)", "[16,32)"]
    labels = ["1-7", "4-15", "4-31", "16-31"]
    vals0 = [ks[(ks.method == "none") & (ks.band == b)].logspec.iloc[0] for b in bands]
    vals1 = [ks[(ks.method == "transfer_ref") & (ks.band == b)].logspec.iloc[0] for b in bands]
    x = np.arange(len(bands)); w = 0.36
    ax.bar(x - w / 2, vals0, w, color=CORAL, label="uncorrected")
    ax.bar(x + w / 2, vals1, w, color=PURPLE, label="SymCancel")
    for xi, a, b in zip(x, vals0, vals1):
        ax.text(xi, max(a, b) * 1.12 + 0.15, f"{b/a:.2f}×", ha="center",
                va="bottom", fontsize=6.4, color="0.25")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_yscale("log"); ax.set_ylim(0.03, 45)
    ax.set_xlabel("Spectral band (mode index)"); ax.set_ylabel("Log-spectrum error")
    ax.set_title("(a) KS neural surrogate")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.2,
              columnspacing=0.5, borderaxespad=0.15, fontsize=6.8)

    ax = axes[0, 1]
    cases = [("ns_solver", "fd", "upwind"), ("ns_solver", "fd", "centered"),
             ("ns_surrogate", "cnn2d", "upwind_fd")]
    clabels = ["FD up", "FD cen", "CNN$_2$D"]
    methods = [("none", CORAL), ("post_transfer2d", PURPLE),
               ("post_transfer2d_a0.25", TEAL)]
    mnames = ["none", "full", "$\\alpha{=}.25$"]
    x = np.arange(len(cases)); w = 0.25
    for mi, (m, col) in enumerate(methods):
        vals = []
        for sec, arch, cor in cases:
            r = ns[(ns.section == sec) & (ns.arch == arch) & (ns.corpus == cor)
                   & (ns.method == m)]
            vals.append(float(r.roll40.iloc[0]))
        ax.bar(x + (mi - 1) * w, vals, w, color=col, label=mnames[mi])
    ax.set_xticks(x); ax.set_xticklabels(clabels)
    ax.set_yscale("log"); ax.set_ylim(3e-3, 3e8)
    ax.set_ylabel("40-step rollout error")
    ax.set_title("(b) 2D Navier--Stokes")
    ax.legend(frameon=False, loc="upper left", ncol=3, handlelength=1.1,
              columnspacing=0.4, borderaxespad=0.15, fontsize=6.7)

    ax = axes[0, 2]
    for m, lab, col, ls in [("none", "uncorrected", CORAL, "--"),
                            ("post_ref", "post-step", PURPLE, "-"),
                            ("rhs_ref", "RHS-level", TEAL, ":")]:
        g = ts[(ts.system == "burgers") & (ts.method == m)].sort_values("step")
        ref = ts[(ts.system == "burgers") & (ts.method == "reference")].sort_values("step")
        ax.plot(g.step, (g.mean_E.values - ref.mean_E.values) / ref.mean_E.values,
                ls=ls, color=col, label=lab)
    ax.axhline(0, color=GRAY, lw=0.5, zorder=0)
    ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Macro-step"); ax.set_ylabel("$(E-E_{\\rm ref})/E_{\\rm ref}$")
    ax.set_title("(c) Burgers mean energy")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
              loc="lower right", borderaxespad=0.15, fontsize=6.4,
              labelspacing=0.12)

    ax = axes[1, 0]
    for m, lab, col, ls in [("reference", "reference", BLUE, "-"),
                            ("none", "uncorrected", CORAL, "--"),
                            ("post_ref", "post-step", PURPLE, "-")]:
        g = ts[(ts.system == "ks") & (ts.method == m)].sort_values("step")
        ax.plot(g.step, g.mean_E, ls=ls, color=col, label=lab)
    ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Macro-step"); ax.set_ylabel("Mean energy")
    ax.set_title("(d) KS energy")
    ax.legend(frameon=False, loc="lower left", ncol=3, borderaxespad=0.15,
              handlelength=1.2, columnspacing=0.5, fontsize=6.5)

    ax = axes[1, 1]
    lines = [("reference", "reference", BLUE, "-"),
             ("fd_upwind_none", "upwind", CORAL, "--"),
             ("fd_upwind_a0.5", "up. $\\alpha{=}.5$", CORAL, ":"),
             ("fd_centered_none", "centered", TEAL, "--"),
             ("fd_centered_a1", "cen. $\\alpha{=}1$", TEAL, ":")]
    for m, lab, col, ls in lines:
        g = ts[(ts.system == "ns2d") & (ts.method == m)].sort_values("step")
        ax.plot(g.step, g.mean_E, ls=ls, color=col, label=lab)
    ax.set_xlim(0, 120); ax.set_xticks([0, 40, 80, 120])
    ax.set_ylim(0, 42)
    ax.set_xlabel("Macro-step"); ax.set_ylabel("Mean energy")
    ax.set_title("(e) 2D Navier--Stokes energy")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
              loc="upper left", ncol=2, borderaxespad=0.12,
              handlelength=1.1, columnspacing=0.35, labelspacing=0.1, fontsize=5.6)

    ax = axes[1, 2]
    labels, vals, colors = [], [], []
    cases = [
        ("burgers_upwind", "none", "B uc", CORAL),
        ("burgers_upwind", "post_ref", "B post", PURPLE),
        ("ks_upwind", "none", "KS uc", CORAL),
        ("ks_upwind", "post_ref", "KS post", PURPLE),
        ("ns2d", "fd_upwind_none", "NS up", CORAL),
        ("ns2d", "fd_centered_none", "NS cen", CORAL),
        ("ns2d", "fd_centered_a1", "NS full", PURPLE),
    ]
    for sysn, m, lab, col in cases:
        r = st[(st.system == sysn) & (st.method == m)].iloc[0]
        labels.append(lab); vals.append(r.horizon_0p1); colors.append(col)
    x = np.arange(len(vals))
    ax.bar(x, vals, color=colors, width=0.64)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 5, str(int(v)), ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=5.8, rotation=32, ha="right")
    ax.set_ylim(0, 350); ax.set_ylabel("Forecast horizon (steps)")
    ax.set_title("(f) Perturbation growth limit")
    for a in axes.flat:
        style(a)
    fig.subplots_adjust(wspace=0.46, hspace=0.58)
    fig.savefig(os.path.join(FIG, "fig_scope_diag.pdf"))
    fig.savefig(os.path.join(FIG, "fig_scope_diag.png"))
    plt.close(fig)


if __name__ == "__main__":
    phase_coherence()
    scope_diag()
    print("wrote combined figures")
