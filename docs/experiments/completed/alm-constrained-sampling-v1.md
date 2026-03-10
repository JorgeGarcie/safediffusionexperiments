# ALM Constrained Sampling: HJ Reachability + Diffusion for Dynamic Obstacles

## Hypothesis

Augmented Lagrangian constrained sampling with HJ reachability as the constraint function will reduce collision rates from ~20% (baseline) to <5%, without retraining the diffusion model, by giving the constraint "memory" across DDIM denoising steps — something classifier guidance fundamentally lacks.

## Motivation

Classifier guidance fails structurally (28-34% collision, worse than baseline). Three causes: no memory across steps, denoiser overwrites corrections, gradient attenuation through dynamics Jacobian. We need an approach where safety corrections persist.

**Related**:
- Builds on: Constrained Diffusers (Zhang et al. 2025) ALM framework, SafeDiffuser (Xiao et al. 2023) CBF approach
- Enabled by: DeepReach value function training (`scripts/train_deepreach.py`), diffusion policy training (`scripts/train_diffusion.py`)

## Setup

- **Config**: ALM ρ=1.0 (penalty), α=0.5 (step size), safety_margin=0.05, DDIM 20 steps, guidance in last ~6 steps
- **Command**:
      python scripts/evaluate.py --num_episodes 50 --num_seeds 50 \
          --methods baseline guidance projection mppi constrained constrained_layered
- **Seeds**: 50 episodes x 50 seeds
- **Baselines**:
  - No safety: ~20% collision
  - Classifier guidance: 28-34% collision (broken — motivates this work)
  - Post-denoise projection: ~8% collision
  - MPPI filtering: ≤8% expected
- **Control variables**: Same DiffusionPolicy checkpoint, same DeepReach value function, same environment seeds across all methods

### Methods being compared

| Method | Mechanism | Role in paper |
|--------|-----------|---------------|
| baseline | Unguided diffusion | Lower bound |
| guidance | Per-step ∇V on x0_pred | Broken baseline (motivates work) |
| projection | Post-hoc gradient ascent on V | Existing fallback |
| mppi | Sample M, weight by min-V, select best | Strong baseline |
| constrained | ALM dual variables inside DDIM loop | Main contribution (ALM only) |
| constrained_layered | ALM + HJ verification + projection fallback | Main contribution (full system) |

### Diagnostics

    python scripts/diagnostic_plots.py
    python scripts/harness_alm_debug.py

## Results

### 50-episode evaluation (2026-03-09, pre-autograd fix)

Note: these results were collected WITH the in-place autograd bug (see Observations). The ALM gradient was silently broken — the `try/except RuntimeError` in `constrained_sampler.py` swallowed the autograd failure, making ALM a random-direction perturbation rather than a safety correction.

| Method | Collision Rate | Goal Success | Min V (mean) | Compute Time |
|--------|---------------|-------------|-------|--------------|
| Baseline | 20% | 80% | 0.155 | 0.207s |
| Guidance | 36% | 60% | 0.111 | 0.068s |
| Projection | 12% | 70% | 0.158 | 0.048s |
| MPPI | 14% | 28% | 0.214 | 0.040s |
| Constrained | 28% | 68% | 0.113 | 0.128s |
| Constrained+Layered | 16% | 58% | 0.158 | 0.163s |

### Debug harness results (2026-03-09, post-autograd fix)

After fixing the in-place op bug, the harness (`scripts/harness_alm_debug.py`) reveals the ALM gradient computes but has **zero effect on V**:

| Metric | Value |
|--------|-------|
| Raw gradient norm | 0.0006 — 0.003 |
| Correction magnitude (α × normalized) | 0.5 (non-trivial) |
| V delta after correction | **0.0000** (every step) |
| λ accumulation | Works correctly: 0 → 0.97 over 6 steps |
| g (constraint violation) | 0.19, stays constant despite corrections |

### Diagnostic plots (9 hyperparameter combos, 20 episodes each)

λ evolves, g stays flat, min-V stays flat. Pattern identical across all ρ ∈ {1, 5, 10} × α ∈ {0.5, 1, 2}. See `results/diagnostics_*.png`.

## Analysis

### Answers to key questions

1. **Does ALM alone beat projection?** No. ALM-only (28%) is worse than projection (12%) and worse than baseline (20%). With the autograd fix, ALM-only should match baseline (no effect), but won't beat it.

2. **Does layered add value over ALM alone?** Yes, but only because the projection fallback does the work. Constrained+Layered (16%) ≈ Projection (12%). ALM contributes nothing.

3. **Does λ converge or grow unbounded?** λ grows linearly when g > 0 (correct ALM behavior). But it grows because g never decreases — the correction has no effect on V.

4. **Do corrections persist across DDIM steps?** Moot. Corrections don't affect V in the first place. There's nothing to persist or overwrite.

5. **Does safety degrade goal success?** Yes, substantially. Projection: 70% (vs 80% baseline). MPPI: 28% (severe). Constrained+Layered: 58%.

### Root cause: t=0 bottleneck (NOT gradient attenuation)

Initial diagnosis was "gradient attenuation through the dynamics Jacobian chain." This was wrong. The real root cause:

`evaluate_safety_along_trajectory()` includes the initial state (t=0) in the min-V computation. The soft-min (temperature=0.1) puts nearly all weight on the lowest-V waypoint. When the initial state is the most dangerous — which is common — the soft-min focuses entirely on t=0. **No action can change V at t=0 because the robot hasn't moved yet.** The gradient is correctly zero w.r.t. the bottleneck.

After excluding t=0 from the ALM's soft-min, the gradient is small (~0.001-0.008) but **real and directionally correct**. Each DDIM step produces +0.005 improvement in future-waypoint V. Lambda accumulates correctly and g decreases across steps.

### Post-fix ALM results (harness, seed 22)

| DDIM step | g | λ | V_future | future_delta |
|-----------|---|---|----------|-------------|
| 14 (t=25) | 0.138 | 0.000 | -0.157 | +0.005 |
| 15 (t=20) | 0.134 | 0.138 | -0.153 | +0.005 |
| 16 (t=15) | 0.130 | 0.273 | -0.149 | +0.005 |
| 17 (t=10) | 0.125 | 0.403 | -0.145 | +0.005 |
| 18 (t=5)  | 0.120 | 0.528 | -0.140 | +0.005 |
| 19 (t=0)  | 0.115 | 0.648 | -0.136 | +0.003 |

Total improvement: V_future from -0.157 to -0.136 (+0.021). Not enough to cross the safety boundary (needs +0.157), but the mechanism is working. Needs stronger correction (larger α, more guided steps, or inner iterations).

### What works and why

- **Projection** (12% collision) works because it iterates up to 10 gradient steps in physical action space, re-rolling out each time. Each iteration gets a fresh, correctly-directed gradient. It likely also benefits from not including t=0 in its soft-min (need to verify).

- **MPPI** (14% collision) works for safety because it uses no gradients at all — pure sample-and-filter. But kills goal success (28%) because with M=64 samples, there may not be a trajectory that's both safe AND goal-directed.

### Bug found: in-place autograd

`constrained_sampler.py:_compute_alm_gradient()` had in-place tensor ops (`actions_clamped[..., 0] = ...`) that broke the autograd graph. Same bug in `classifier_guidance.py`. The `try/except RuntimeError: pass` silently caught this and skipped the correction. Fixed 2026-03-09 by replacing with `torch.stack([v_clamped, w_clamped], dim=-1)`.

## Observations

- Observation: Classifier guidance makes things WORSE (28-34% vs 20% baseline).
  Evidence: No memory across steps, denoiser overwrites corrections, gradient attenuation. See `docs/design-docs/design.md`.

- Observation: Sign convention V bug caused safety methods to push TOWARD obstacles.
  Evidence: Fixed in `MultiObstacleValue.value()` — now returns `-max_i(V_i)`.

- Observation: In-place tensor operations silently break autograd when used with `torch.autograd.grad()`. The `try/except RuntimeError` pattern masks this failure.
  Evidence: `harness_alm_debug.py` showed zero V-delta despite non-zero correction magnitude. Root cause: `actions_clamped[..., 0] = torch.clamp(...)` is an in-place op on a view.
  **Candidate lesson**: Never use in-place ops (`tensor[..., i] = ...`) in any `@torch.enable_grad()` method. Always use `torch.stack`. And never use bare `except RuntimeError: pass` in gradient code — it hides exactly this kind of bug.

- Observation: ALM gradient correction has zero effect on V even after the autograd fix.
  Evidence: Harness shows V_delta = 0.0000 at every DDIM step where ALM activates, across all seeds and hyperparameters.
  Root cause: Gradient attenuation through 16-step dynamics chain. Same fundamental problem as classifier guidance.

- Observation: The diagnostic script (`scripts/diagnostic_plots.py`) tested only initial planning calls, not re-planning steps during episodes. This hid the problem — most initial conditions are safe, so ALM never activated.
  Evidence: Only 1/30 seeds had ALM activation in the harness.

## Decision

**Modify.** ALM mechanism is working after the t=0 fix — corrections are real, consistent, and directionally correct. But the per-step improvement (+0.005) is too small to overcome significant constraint violations within 6 guided DDIM steps. Need to amplify the correction:

- Increase α (step size) — currently 0.5, try 2.0-5.0
- Extend guidance to more DDIM steps — currently last 6 (t≤25), try all 20
- Multiple inner correction steps per DDIM step
- Also check: does projection's soft-min include t=0? If so, fix it too and re-evaluate.

**Keep** the layered architecture regardless — it provides safety guarantees independent of ALM tuning.

## Next Steps

- [x] Run full evaluation campaign (50 episodes) — done 2026-03-09
- [x] Generate ALM diagnostic plots — done 2026-03-09
- [x] Build debug harness to understand ALM failure — done 2026-03-09
- [x] Identify root cause: t=0 bottleneck in soft-min, not gradient attenuation — 2026-03-09
- [x] Fix: exclude t=0 from ALM soft-min — verified +0.005/step improvement — 2026-03-09
- [x] Update `docs/design-docs/design.md` with t=0 bottleneck finding — 2026-03-09
- [x] Update `docs/design-docs/lessons-learned.md` — 2026-03-09
- [ ] Check if projection.py also includes t=0 in soft-min (likely same issue)
- [ ] Re-run 50-episode eval with autograd fix + t=0 exclusion
- [ ] Amplify ALM correction: tune α, extend guided steps, inner iterations
- [ ] Re-run diagnostics with fixed ALM

## Positioning Against Prior Work

### vs Constrained Diffusers (Zhang et al. 2025)

We build on their ALM/PD framework but address reviewer critiques: HJ value (not generic constraint) for stronger guarantees, action space (no IDM fragility), layered fallback (safety doesn't depend on ALM convergence alone), dynamic obstacles.

**New finding**: Their ALM approach likely suffers the same gradient attenuation in action-space diffusion with dynamics rollout. Their experiments were in state-space (with IDM), which avoids this chain. Our action-space formulation exposes the problem.

### vs SafeDiffuser (Xiao et al. 2023)

Their CBFs are local/myopic; our HJ V(x,t) encodes the full BRT. They don't handle dynamic obstacles. Their QP per step is more expensive than our gradient-based ALM update.

### Our Differentiator

The honest differentiator at this point is:
1. Empirical diagnosis of why gradient-based in-loop correction fails in action-space diffusion
2. HJ reachability as unified constraint + verifier for dynamic obstacles
3. Layered safety architecture with proven fallback
