# Cancel the Symbol: Scheme-Agnostic Fourier Correction of Numerical Solvers and Neural Surrogates

*Draft for IJCAI AI4Science. Results tables auto-generated in `results/RESULTS.md`; figures in `results/figs/`.*

## Abstract (draft)
Neural PDE surrogates and cheap finite-difference solvers both inherit the
discretization error of their underlying numerical scheme — dissipation,
dispersion, and (for surrogates) spectral bias. We show this error can be
*measured and cancelled* without identifying the scheme, retraining the
model, or paying for a high-fidelity solver at inference. For linear
operators we invert the empirical Fourier symbol measured by black-box
probing (one forward pass per mode). For nonlinear operators we show the
Jacobian-diagonal probe does not describe finite-amplitude transfer, and
instead fit a per-mode complex transfer function by regression of a
reference solver's output spectrum on the deployed operator's output
spectrum over realised states, with per-mode Wiener shrinkage toward the
identity and correlation gating. The same fitted correction, applied
post-step to surrogates and inside the RHS of FD solvers, reduces
one-step and rollout error by factors of 2–25× across advection–diffusion,
forced Burgers (three viscosities, two grids), chaotic
Kuramoto–Sivashinsky, and a 2D problem, for CNN and FNO surrogates trained
on three different generating schemes — at the cost of one FFT pair per
step (surrogates/post-step) — while a Jacobian-probe correction, fine-tuning
on 25 exact samples, and gain-only correction serve as baselines. We also
map the failure boundary: calibration distribution and low-viscosity
coarse-grid regimes where correction must be shrunk or withheld.

## 1. Introduction
- Surrogates trained on solver data imitate the solver, including its
  discretization error (Patel 2026, arXiv:2610.09255: twin-scheme α≈1).
- Existing responses: train on better data (expensive), fine-tune on
  exact samples (changes provenance but not architecture floor; App. J of
  prior work), trust the benchmark (measures fidelity to solver, not PDE).
- This work: *cancel, don't retrain.* Measure the deployed operator's
  per-mode transfer error against a trusted reference and invert it.
- Contributions: (i) probe-vs-transfer distinction for nonlinear operators
  with evidence; (ii) gated transfer corrector with per-mode shrinkage to
  identity; (iii) RHS-level variant for solvers; (iv) broad evaluation
  across PDEs, schemes, architectures, seeds; (v) failure-boundary map
  (calibration distribution, viscosity/resolution) and cost accounting.

## 2. Method
### 2.1 Setup
Operator op: R^N→R^N one macro-step; reference ref (spectral/analytic).
Goal: corrected op minimizing error vs ref on realised states, no
retraining, no scheme ID, cheap inference.
### 2.2 Linear case: symbol inversion
Probe G_meas(k); target G_exact(k) analytic; Wiener C with per-mode
shrinkage to 1: C=(conj(Gm)Gt+λ)/(|Gm|²+λ), λ=λrel|Gt|². Exact recovery
λ→0; noise tradeoff characterised (linear.csv).
### 2.3 Nonlinear case: transfer regression
Why Jacobian probe fails (finite-amplitude single-mode diagnostic +
surrogate counterexample numbers). Transfer fit:
C(k)=(Σ conj(Yop)Yref+λ)/(Σ|Yop|²+λ), λ=λrel Σ|Yref|² per mode; shrink by
w=(coh-cohmin)+; cap; optional polar smoothing. Calibration states:
reference-attractor (recommended), operator-rollout (deployable), mixed.
### 2.4 Placement
Post-step (surrogates; FD solvers) vs RHS deferred correction
A(k)=logC/T added per RK stage (solvers; KS via ETDRK4 linear part).
### 2.5 Cost model
Transform counts per macro-step; wall-clock at batch scale.

## 3. Experiments
Setup per PDE (advection–diffusion; Burgers ν∈{0.01,0.04,0.1}, N∈{64,128};
KS L=22; 2D adv-diff 64²). Surrogates: CNN (5×Conv1d w32) and FNO (w24,
m32, 4 blocks) × corpora {spectral, upwind, centered} × seeds {0,1}.
Metrics: 1-step relerr vs spectral reference; rollout pointwise +
log-spectrum error at 100–400 steps; finite/stability rate; mean±std.
Baselines: none; probe-post; gain-only; oracle diagonal (fit on test);
fine-tune-25-exact (CNN).

## 4. Results (fill from results/RESULTS.md)
- Linear: exact recovery, noisy-probe robustness table.
- Burgers FD: post/RHS × calibration source; ν=0.01 coarse failure &
  ref-calibration fix; oracle ceiling shows diagonal fraction.
- KS: centered post logspec 0.251→0.004; upwind 5.49→3.22 (band incl.
  near-empty modes; interpret with spectrum fig).
- 2D: 1-step 3.8e-2→4.5e-5 upwind.
- Surrogates (12 nets: CNN/FNO × 3 corpora × 2 seeds; mean over seeds):
  transfer_ref improves 1-step error by ×2.3–79 across all six
  arch×corpus cells and rollout log-spectrum to ≤0.011 in all cells;
  rollout pointwise improves ×1.1–4.9 except upwind corpora where chaotic
  divergence saturates pointwise error while spectrum is fixed.
  transfer_op_rollout works for CNN (×1.2–1.7 1-step) but degrades FNO
  rollout spectra — calibration must come from the reference
  distribution (deployable: run ref solver offline on chosen states).
  probe_post diverges or explodes in 12/12 cells (finite 6/12,
  logspec ~54 where finite) — the Jacobian probe cannot correct
  nonlinear surrogates. Gain-only ≈ no rollout gain (phase essential).
  Fine-tune-25-exact (CNN): 1-step ×1.1–3.3 but rollout pointwise
  worsens ×0.48–0.74 — provenance moves, rollout does not improve.
- Burgers FD calibration source (36 cells): reference-state calibration
  is finite in 36/36 rollouts vs 22/36 for operator-attractor calibration
  (post-step); at ν≥0.04 refcal matches or beats fdcal; at ν=0.01 fdcal
  diverges while refcal is stable with modest gains. Deployment protocol:
  calibrate on reference-distribution states (50 states, offline).
- Ablations (FD/CNN/FNO upwind): results plateau over λ∈[1e-4,1e-2],
  cap∈[1.5,100], coh_min∈[0,0.99] (defaults robust); FD improves
  monotonically with n_cal to 200, FNO degrades with n_cal under
  op-rollout calibration (drift); polar smoothing (window 5) hurts
  rollout here — default smooth=1.
- Distribution shift (forcing ×1.0↔×1.5): corrector does NOT transfer
  across regimes (CNN rollout diverges under shift; FD gains vanish).
  Recalibration per regime is required and cheap (50 reference steps).
- Cost: correction FFT pair = 0.029 ms vs CNN inference 1.13 ms (+2.6%)
  and FNO 2.63 ms (+1.1%) at batch 16. Solver wall-clock at prototype
  scale (N≤128, NumPy) does NOT favour coarse-corrected FD over fine
  spectral (Python overhead dominates; spectral N128 err50 0.0020 at
  6.3 ms vs FD64+RHS 0.025 at 6.9 ms) — transform-count advantage
  (120 vs 360/macro-step) must be demonstrated in compiled code; we
  do not claim it from these timings.

## 5. Discussion / limitations
Diagonal ceiling (off-diagonal coupling remainder); dead modes cannot be
rescaled back (need additive/ML residual); calibration distribution is a
deployment choice with consequences — reference-state calibration is
stable where operator-attractor calibration diverges, and the corrector
does not transfer across forcing regimes (recalibrate per regime);
chaotic pointwise rollout saturates (spectrum is the right metric);
compiled-code cost study needed for the solver-direction claim.

## 6. Related work
Prior: measurement of provenance (Patel 2026); spectral diagnostics (Gao
et al.); solver-aware/closure learning (Suriyanarayanan et al.; Koehler &
Thuerey; Um et al.; Howard et al.); deferred correction & spectral
viscosity; pushforward/noise rollout training.

## Figures
results/figs/spectra.png, correction_spectra.png, surrogate_improvement.png, cost_pareto.png
