"""Recompute finetune25 baseline correctly (models.finetune bug fix) and patch CSV."""
import copy
import numpy as np
import pandas as pd
import torch
from solvers import BurgersSolver
from suite import get_net, get_corpus, rollout_eval, relerr
from models import finetune, op_of

spec = BurgersSolver(n=128, nu=0.04, convection="spectral")
held_ics = np.concatenate([(np.sin(spec.x + 7 + s) + 0.5 * np.sin(2 * spec.x + 3 + s))[None, :] for s in range(4)])
held_states = []
for s in range(4):
    tr = spec.rollout(held_ics[s:s + 1], 120, warmup=800)[:, 0, :]
    held_states.append(tr[::20])
held = np.concatenate(held_states)[:32]
yref = spec.step(held)
ic_state = np.concatenate([spec.rollout(held_ics[s:s + 1], 1, warmup=800)[-1] for s in range(4)])
Xs, Ys = get_corpus("spectral")

df = pd.read_csv("results/surrogates.csv")
df = df[df.method != "finetune25_exact"]
rows = []
for corpus in ("spectral", "upwind"):
    net = get_net("cnn", corpus, 0)
    net_ft = copy.deepcopy(net)
    idx = np.random.default_rng(0).choice(len(Xs), 25, replace=False)
    finetune(net_ft, Xs[idx], Ys[idx], epochs=30, lr=1e-4)
    op = op_of(net_ft)
    r = rollout_eval(op, spec.step, ic_state, 200, (16, 40))
    row = dict(section="surrogates", arch="cnn", corpus=corpus, seed=0,
               method="finetune25_exact", corr_1step=relerr(op(held), yref),
               roll200=r["roll"], logspec=r["logspec"], finite=r["finite"])
    rows.append(row); print(row, flush=True)
df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
df.to_csv("results/surrogates.csv", index=False)
print(f"patched surrogates.csv rows={len(df)}")
