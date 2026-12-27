"""Distribution-shift robustness: fit corrector at forcing x1.0, deploy at x1.5 (and reverse)."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from solvers import BurgersSolver
from corrector import transfer_correction, apply_correction
from suite import rollout_eval, relerr, save_rows
from models import op_of
from suite import get_net

rows = []
n, nu = 128, 0.04
x = np.linspace(0, 2 * np.pi, n, endpoint=False)
f1 = 0.3 * (np.sin(x) + np.sin(2 * x + 1) + 0.5 * np.sin(3 * x + 2))

def get_states(scale, seed_ic=7):
    s = BurgersSolver(n=n, nu=nu, convection="spectral", forcing=f1 * scale)
    u0 = (np.sin(s.x + seed_ic) + 0.5 * np.sin(2 * s.x + 3))[None, :]
    tr = s.rollout(u0, 300, warmup=800)[:, 0, :]
    return s, tr

spec1, traj1 = get_states(1.0)
spec15, traj15 = get_states(1.5)
cal1, held1 = traj1[100:300:4][:50], traj1[::15][:16]
cal15, held15 = traj15[100:300:4][:50], traj15[::15][:16]

fd = BurgersSolver(n=n, nu=nu, convection="upwind")
net = get_net("cnn", "upwind", 0)
ops = {"fd_upwind": fd.step, "cnn_upwind": op_of(net)}

for oname, op in ops.items():
    # fit op->spec1 on unshifted cal, deploy on shifted held (ref outputs from spec15)
    C, _ = transfer_correction(op, spec1.step, cal1, lam_rel=1e-3, cap=3.0)
    corr = apply_correction(op, C)
    y15 = spec15.step(held15)
    r_same = rollout_eval(corr, spec15.step, held15[:4], 100, (16, 40))
    rows.append(dict(op=oname, fit="x1.0", test="x1.5", base_1step=relerr(op(held15), y15),
                     corr_1step=relerr(corr(held15), y15), roll100=r_same["roll"],
                     logspec=r_same["logspec"], finite=r_same["finite"]))
    print(rows[-1], flush=True)
    rb = rollout_eval(op, spec15.step, held15[:4], 100, (16, 40))
    rows.append(dict(op=oname, fit="none", test="x1.5", base_1step=relerr(op(held15), y15),
                     corr_1step=relerr(op(held15), y15), roll100=rb["roll"],
                     logspec=rb["logspec"], finite=rb["finite"]))
    # reverse
    C2, _ = transfer_correction(op, spec15.step, cal15, lam_rel=1e-3, cap=3.0)
    corr2 = apply_correction(op, C2)
    y1 = spec1.step(held1)
    r2 = rollout_eval(corr2, spec1.step, held1[:4], 100, (16, 40))
    rows.append(dict(op=oname, fit="x1.5", test="x1.0", base_1step=relerr(op(held1), y1),
                     corr_1step=relerr(corr2(held1), y1), roll100=r2["roll"],
                     logspec=r2["logspec"], finite=r2["finite"]))
    print(rows[-1], flush=True)
    rb2 = rollout_eval(op, spec1.step, held1[:4], 100, (16, 40))
    rows.append(dict(op=oname, fit="none", test="x1.0", base_1step=relerr(op(held1), y1),
                     corr_1step=relerr(op(held1), y1), roll100=rb2["roll"],
                     logspec=rb2["logspec"], finite=rb2["finite"]))
save_rows("shift", rows)
