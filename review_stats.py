"""Paired bootstrap CIs and sign tests over the 12 primary surrogate cells."""
import csv
import math
import os
import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def boot_ci(logr, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(logr), size=(n_boot, len(logr)))
    vals = np.mean(logr[idx], axis=1)
    return float(np.exp(np.percentile(vals, 2.5))), float(np.exp(np.percentile(vals, 97.5)))


def sign_p(wins, n):
    k = max(wins, n - wins)
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n))


def main():
    base = pd.read_csv(os.path.join(RES, "review_surrogates.csv"))
    key = ["arch", "corpus", "seed"]
    b = base[base.method == "none"].set_index(key)
    rows = []
    for fname in ("review_surrogates.csv", "review_surrogate_variants.csv"):
        df = pd.read_csv(os.path.join(RES, fname))
        if "arch" not in df:
            continue
        df = df[df.arch.isin(b.index.get_level_values(0).unique())]
        for method in sorted(df.method.unique()):
            sub = df[df.method == method].set_index(key)
            if method == "none" and fname == "review_surrogates.csv":
                continue
            # align cells present in both
            common = sub.index.intersection(b.index)
            if len(common) != 12:
                continue
            for metric in ("corr_1step", "roll200", "logspec"):
                r = b.loc[common, metric] / sub.loc[common, metric]
                r = r.replace([np.inf, -np.inf], np.nan).dropna()
                if len(r) == 0:
                    continue
                logr = np.log(r.values)
                lo, hi = boot_ci(logr)
                wins = int((r.values > 1).sum())
                rows.append(dict(source=fname, method=method, metric=metric,
                                 n=int(len(r)),
                                 gmean_ratio=float(np.exp(np.mean(logr))),
                                 ci_low=lo, ci_high=hi,
                                 wins=wins,
                                 sign_p=sign_p(wins, len(r))))
    out = os.path.join(RES, "review_surrogate_stats.csv")
    keys = ["source", "method", "metric", "n", "gmean_ratio", "ci_low",
            "ci_high", "wins", "sign_p"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
