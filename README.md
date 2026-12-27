# From diagnosis to cancellation: a scheme-agnostic symbol corrector

Builds on *The Symbol of the Surrogate* (arXiv:2610.09255), which showed a
surrogate's empirical Fourier symbol $\hat G_\theta(k)$ sits on its training
scheme's symbol, $\alpha(k)\approx1$. That paper only measures this.
This project tests whether the same measurement can be *inverted*:

$$\hat u^+ = \mathcal F^{-1}\big[\,C(k)\,\mathcal F[\,\mathrm{op}(u)\,]\,\big],
\qquad C(k)\approx G_{\rm exact}(k)/G_{\rm meas}(k)$$

with $G_{\rm meas}$ obtained by black-box probing (one forward pass per
mode, exactly as in the paper) and $G_{\rm exact}$ from the PDE (linear
problems) or by probing a trusted reference solver on the same base states
(nonlinear problems). **No scheme identification is needed** — the probe
sees whatever operator is deployed. This is what makes one corrector cover
both directions at once:

1. **Cheap solver + corrector.** Coarse/first-order FD solver (few
   substeps, no dealiasing FFTs per RK stage) + one FFT pair per macro-step
   vs. a fine spectral solver (several FFTs per stage × stages × substeps).
2. **Surrogate + corrector.** An FNO/CNN trained on *any* scheme (usually
   unknown to the corrector) gets the same post-step filter; correction
   cost is one FFT pair on top of surrogate inference, negligible either way.

Basu's claim — "networks copy or cancel the solver's error; a Fourier probe
measures how much, 1D to production reacting flow, and predicts a-posteriori
error and stability" — becomes three falsifiable hypotheses here:
(H1) the probe-measured ratio $C(k)$ predicts the *sign and size* of the
error committed against a scheme-independent reference;
(H2) applying $C$ reduces that error (pointwise and/or spectrally) without
training, for operators whose provenance the corrector was not told;
(H3) the corrected cheap operator reaches reference accuracy at lower
cost (FFT/fLOP count and wall-clock) than the reference operator itself.

## What the prototype shows so far

Run: `experiment.py` (linear + FD Burgers), `surrogate_experiment.py`
(CNN surrogates), `transfer_test.py`, `rhs_correction_test.py`.
Reference throughout: dealiased spectral Burgers at the paper's setting
($N{=}128$, $M{=}15$, $\nu{=}0.04$) unless stated.

- **Linear advection:** blind correction recovers the exact evolution to
  round-off for upwind, CN and Lax–Wendroff ($\lambda{=}0$); with Wiener
  regularisation there is a clean tradeoff — small $\lambda$ gives
  $10^{-4}$ one-step error but phase residuals compound over rollouts.
  (Expected: for linear problems $C\cdot G_{\rm scheme}=G_{\rm exact}$
  identically, so this validates the plumbing, not the idea.)
- **Key distinction — probe vs transfer (new finding).** The paper's
  Jacobian-diagonal probe does *not* describe a nonlinear operator's
  finite-amplitude per-mode transfer: for our CNN surrogate the probe
  reports $|G_{\rm surr}|/|G_{\rm spec}|\approx0.38$ at $k{=}5$ while the
  surrogate's one-step error vs spectral is $2.4\times10^{-3}$ (measured
  finite-amplitude single-mode ratio: 0.71 at $k{=}5$, 0.27–0.43 at
  $k{=}10$ depending on amplitude, vs 0.13 from the base-state probe).
  Realised mode content arrives largely via coupling, not diagonal
  self-response, so probe-ratio correction applied to a surrogate's
  *total* output double-counts and diverges in rollout even at
  $\max|C|\approx1.2$–1.5. The fix is a **distribution-regression
  transfer corrector** (`transfer_correction`): per-mode complex LS fit
  of ref-output spectrum on op-output spectrum over real states,
  per-mode Wiener shrinkage *toward $C{=}1$* (shrinking toward 0 — the
  naive form — deletes high-$k$ modes and was a real bug we hit),
  gated by per-mode output correlation. Scheme-blind, fitted on
  50 calibration states, evaluated on held-out states:
  - spectral-trained CNN: 1-step $2.43{\times}10^{-3}\to8.1{\times}10^{-4}$,
    rollout-200 $5.5{\times}10^{-2}\to9.8{\times}10^{-3}$, log-spec $\to{\sim}0$;
  - upwind-trained CNN (corrector never told): 1-step
    $1.85{\times}10^{-2}\to5.2{\times}10^{-3}$, log-spec $0.217\to0.009$
    (rollout *pointwise* error slightly worse, $8.5\to9.7\times10^{-2}$ —
    chaotic phase divergence dominates that metric; spectrum is fixed);
  - upwind FD solver, post-step: rollout-100 $2.4{\times}10^{-2}\to5.2{\times}10^{-3}$,
    log-spec $0.219\to0.008$.
- **Solvers: correct in the RHS, not post-step.** Adding the fitted term
  $A(k)=\log C(k)/T_{\rm macro}$ to the FD solver's RHS (deferred /
  modified-equation correction, so coupling sees a corrected linear
  operator) beats post-step filtering on Burgers: $N{=}128$ upwind
  rollout-100 $2.56{\times}10^{-2}\to5.5{\times}10^{-3}$, log-spec
  $0.226\to0.051$; centered 1-step halved ($1.9{\times}10^{-3}\to9.8{\times}10^{-4}$);
  coarse $N{=}64$ upwind log-spec $0.508\to0.047$.
- **Cost: structural only, honestly.** Transform counts per macro-step:
  spectral RK4 ≈360, FD+RHS-correction ≈120, FD+post-step = 2,
  surrogate+corrector = surrogate + 2. NumPy wall-clock at $N\le1024$ is
  Python-overhead-dominated (and explicit-$dt$ stability caps $N$), so
  equal-accuracy timing must be done in compiled code — the claim to
  test there is coarse-corrected vs fine-spectral at matched error.

## Design principles for a *general-purpose* corrector

1. **Probe, don't identify.** Never fit "which scheme"; fit $C(k)$ directly.
   Train/validate the corrector across several base operators so it cannot
   secretly memorise one scheme's signature.
2. **Regularise by coherence, not by hope.** $C(k)$ is trusted only where
   (a) the ensemble probe responses are coherent across base states,
   (b) $|G_{\rm meas}|$ is not ~0 (no information to invert), and
   (c) $|G_{\rm exact}|$ is not ~0 (nothing to restore). Elsewhere $C\to1$.
3. **Smooth in polar coordinates** ($\log|C|$, unwrapped phase); smoothing
   complex $C$ across $k$ attenuates rotating phases.
4. **Ensemble least squares, not ratio-of-averages:** per mode,
   $C=\sum_b \overline{G^{b}_{\rm meas}}G^{b}_{\rm tgt}/\sum_b|G^{b}_{\rm meas}|^2$
   over base states $b$ — correct when each base carries a different phase.
5. **Report rollout and spectrum, not just one-step.** One-step wins can be
   rollout losses (phase compounding; dead-mode amplification).
6. **Cost accounting in transforms, not just wall-clock.** At $N{=}128$ in
   NumPy, overhead dominates; the structural count (corrector = 2 transforms
   per macro-step) is the claim, wall-clock is checked at larger $N$/batch.

## IJCAI suite (complete)

`suite.py {linear,burgers_fd,surrogates,ablations,ks,twod,cost}` →
`results/*.csv` (856 rows total), `summarize.py` → `results/RESULTS.md`,
`make_figs.py` → `results/figs/*.png`, `shift_test.py` (distribution-shift
robustness), `fix_finetune.py` (fine-tune-25 baseline). Paper draft:
`PAPER.md`. Key additions over the prototype: FNO × CNN × 3 corpora ×
2 seeds; KS + 2D; probe/gain-only/oracle/fine-tune baselines; ablations;
reference- vs operator-state calibration (reference calibration finite
36/36 vs 22/36); cost Pareto (correction = +1–3% of surrogate inference;
solver wall-clock claim explicitly not made at prototype scale).

## Roadmap

- [x] Surrogate correction (transfer corrector, both corpora).
- [x] RHS-level (modified-equation) correction for FD solvers on Burgers.
- [ ] Equal-accuracy cost comparison coarse-corrected vs fine-spectral
      in compiled code; splitting variant of RHS correction (one
      multiplier per substep instead of per RK stage) to cut transforms.
- [ ] ML residual corrector: state-conditioned per-mode multiplier
      $\delta(\log|C|,\angle C)$ on top of the transfer fit, trained
      across multiple base operators; bounded output; same gating.
      (This is where dead-mode information can be *rebuilt* rather than
      rescaled — the diagonal corrector provably cannot.)
- [ ] Advection–diffusion / variable-coefficient linear tests where
      $G_{\rm exact}$ is analytic but the scheme is not translation-
      invariant; then 2D / reacting-flow sketch: radial-bin transfer
      per species, calibration cost amortised over a campaign.

## Files

- `corrector.py` — probing, ensemble Wiener correction with gating,
  polar smoothing, operator wrapper.
- `solvers.py` — advection symbols; forced Burgers (upwind/centered FD,
  dealiased spectral) at the paper's setting.
- `experiment.py` — linear + Burgers FD tests.
- `surrogate_experiment.py` — Direction-2 test (CNN surrogates; probe-based
  correction, which fails instructively — see above; trained nets cached
  as `net_spectral.pt` / `net_upwind.pt`).
- `transfer_test.py` — probe-vs-finite-amplitude diagnostic + transfer
  corrector results.
- `rhs_correction_test.py` — RHS-level correction for FD Burgers solvers.
