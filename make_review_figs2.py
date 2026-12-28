"""Physical diagnostics figure (vector PDF, sans-serif)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figs")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
plt.rcParams.update({
    "font.size": 10.0, "axes.labelsize": 9.8, "axes.titlesize": 10.0,
    "legend.fontsize": 8.4, "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "lines.linewidth": 1.5, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
PURPLE, BLUE, CORAL, TEAL, GRAY = "#483e8c", "#1b76d2", "#dc8969", "#1b9e77", "#6b6b6b"

def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", ls="--", lw=0.42, color="0.84", alpha=0.8)
    ax.tick_params(length=3.0, width=0.8, pad=2.5)
    for s in ax.spines.values():
        s.set_linewidth(0.8)

def main():
    ts = pd.read_csv(os.path.join(RES, "diagnostics_timeseries.csv"))
    st = pd.read_csv(os.path.join(RES, "diagnostics_stats.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.05))

    # (a) Burgers energy relative deviation from reference.
    ax = axes[0, 0]
    for m, lab, col, ls in [
            ("none", "uncorrected", CORAL, "--"),
            ("post_ref", "post-step", PURPLE, "-"),
            ("rhs_ref", "RHS-level", TEAL, ":")]:
        g = ts[(ts.system == "burgers") & (ts.method == m)].sort_values("step")
        ref = ts[(ts.system == "burgers") & (ts.method == "reference")].sort_values("step")
        ax.plot(g.step, (g.mean_E.values - ref.mean_E.values) / ref.mean_E.values,
                ls=ls, color=col, label=lab)
    ax.axhline(0, color=GRAY, lw=0.6, zorder=0)
    ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Macro-step"); ax.set_ylabel(r"$(E-E_{\rm ref})/E_{\rm ref}$")
    ax.set_title("(a) Burgers mean energy")
    ax.legend(frameon=False, loc="lower left", borderaxespad=0.2, labelspacing=0.2)

    # (b) KS energy evolution.
    ax = axes[0, 1]
    for m, lab, col, ls in [("reference", "reference", BLUE, "-"),
                            ("none", "uncorrected", CORAL, "--"),
                            ("post_ref", "post-step", PURPLE, "-")]:
        g = ts[(ts.system == "ks") & (ts.method == m)].sort_values("step")
        ax.plot(g.step, g.mean_E, ls=ls, color=col, label=lab)
    ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Macro-step"); ax.set_ylabel("Mean energy")
    ax.set_title("(b) Kuramoto--Sivashinsky energy")
    ax.legend(frameon=False, loc="lower left", ncol=3, borderaxespad=0.2,
              handlelength=1.4, columnspacing=0.7)

    # (c) 2D NS mean energy.
    ax = axes[1, 0]
    lines = [("reference", "reference", BLUE, "-"),
             ("fd_upwind_none", "upwind", CORAL, "--"),
             ("fd_upwind_a0.5", r"upwind, $\alpha{=}0.5$", CORAL, ":"),
             ("fd_centered_none", "centered", TEAL, "--"),
             ("fd_centered_a1", r"centered, $\alpha{=}1$", TEAL, ":")]
    for m, lab, col, ls in lines:
        g = ts[(ts.system == "ns2d") & (ts.method == m)].sort_values("step")
        ax.plot(g.step, g.mean_E, ls=ls, color=col, label=lab)
    ax.set_xlim(0, 120); ax.set_xticks([0, 40, 80, 120])
    ax.set_xlabel("Macro-step"); ax.set_ylabel("Mean energy")
    ax.set_title("(c) 2D Navier--Stokes energy")
    ax.legend(frameon=False, loc="upper left", ncol=2, borderaxespad=0.2,
              handlelength=1.4, columnspacing=0.6, labelspacing=0.15,
              fontsize=7.4)

    # (d) Forecast validity horizon (first step where relative error > 0.1).
    ax = axes[1, 1]
    labels, vals, colors = [], [], []
    cases = [
        ("burgers_upwind", "none", "Burgers\nuc", CORAL),
        ("burgers_upwind", "post_ref", "Burgers\npost", PURPLE),
        ("ks_upwind", "none", "KS\nuc", CORAL),
        ("ks_upwind", "post_ref", "KS\npost", PURPLE),
        ("ns2d", "fd_upwind_none", "NS up\nuc", CORAL),
        ("ns2d", "fd_centered_none", "NS cen\nuc", CORAL),
        ("ns2d", "fd_centered_a1", "NS cen\nfull", PURPLE),
    ]
    for sysn, m, lab, col in cases:
        r = st[(st.system == sysn) & (st.method == m)].iloc[0]
        labels.append(lab); vals.append(r.horizon_0p1); colors.append(col)
    x = np.arange(len(vals))
    ax.bar(x, vals, color=colors, width=0.66)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 5, str(int(v)), ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0, 350)
    ax.set_ylabel("Forecast horizon (steps)")
    ax.set_title("(d) Perturbation growth limit")
    for a in axes.flat:
        style(a)
    fig.subplots_adjust(wspace=0.33, hspace=0.52)
    fig.savefig(os.path.join(FIG, "fig_diagnostics.pdf"))
    fig.savefig(os.path.join(FIG, "fig_diagnostics.png"))
    plt.close(fig)

if __name__ == "__main__":
    main()
    print("wrote fig_diagnostics")
