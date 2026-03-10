# HJ Reachability + Constrained Diffusion Sampling for Dynamic Obstacles

This ExecPlan is a living document maintained per docs/exec-plans/plans.md.

## Purpose / Big Picture

After this work, the safe diffusion policy system will have two new safety methods that reduce collision rates from ~20% (baseline) to <5%, without retraining the diffusion model per scenario. A user can run `python scripts/evaluate.py --methods baseline guidance projection mppi constrained constrained_layered` and see a comparison table proving the improvement.

The key contribution is integrating HJ reachability value functions as constraint operators inside diffusion sampling, with dynamic obstacle generalization — something neither SafeDiffuser nor Constrained Diffusers has demonstrated.

## Progress

- [x] (pre-existing) Trained DiffusionPolicy on expert demonstrations
- [x] (pre-existing) Trained DeepReach value function via HJI PDE
- [x] (pre-existing) Diagnosed classifier guidance structural failure (28-34% collision)
- [x] (pre-existing) Implemented post-denoise projection (~8% collision)
- [x] (pre-existing) Implemented MPPI filtering (Path A — `safety/mppi_filter.py`)
- [x] (pre-existing) Implemented ALM constrained sampler (Path B — `safety/constrained_sampler.py`)
- [x] (pre-existing) Added evaluation support for all methods in `scripts/evaluate.py`
- [x] (pre-existing) Created diagnostic plotting (`scripts/diagnostic_plots.py`)
- [ ] Run full evaluation campaign (50 episodes x 50 seeds, all methods)
- [ ] Generate ALM diagnostic plots (λ convergence, constraint violations)
- [ ] Ablation study: ALM-only vs ALM+layered vs projection-only
- [ ] Tune ALM hyperparameters (ρ, α) if collision rate >5%
- [ ] Generate paper figures (trajectory comparisons, metrics table)

## Context and Orientation

The repository implements safe trajectory planning for a Dubins car (a simple robot that moves forward and turns) navigating around moving circular obstacles.

Key files involved in this plan:

- `safety/constrained_sampler.py` — ALM constrained sampling. Uses dual variable λ that accumulates across DDIM denoising steps, giving the constraint "memory" (solving classifier guidance's core failure). Includes layered fallback: ALM in-loop → HJ verification → projection.
- `safety/mppi_filter.py` — MPPI importance-weighted filtering. Samples M trajectories, weights by safety value, selects best. Strong baseline but not a contribution.
- `safety/projection.py` — Post-hoc gradient ascent on V. Proven at ~8% collision. Used as fallback layer.
- `safety/dynamics.py` — Differentiable Dubins rollout. All safety methods depend on `forward_rollout()` and `evaluate_safety_along_trajectory()`.
- `models/deepreach_value.py` — HJ value function. V > 0 = safe. `MultiObstacleValue` composes per-obstacle via conservative min.
- `scripts/evaluate.py` — Runs all methods in DubinsCarEnv with receding horizon control (plan 16 steps, execute 4, re-plan).

The sign convention: V > 0 means safe, V ≤ 0 means inside the backward reachable tube (inevitable collision). `MultiObstacleValue.value()` returns `-max_i(V_i)` after a sign bug fix.

## Plan of Work

The implementation of all safety methods is complete. The remaining work is evaluation and analysis.

First, run the full evaluation campaign across all methods with sufficient statistical power (50 episodes, 50 seeds). This uses `scripts/evaluate.py` which already supports all methods. Second, generate ALM diagnostic plots using `scripts/diagnostic_plots.py` to verify that dual variables converge and constraints are satisfied. Third, if collision rates exceed 5%, tune ALM hyperparameters ρ (penalty aggressiveness) and α (gradient step size) in `safety/constrained_sampler.py`. Fourth, generate publication-quality figures.

## Concrete Steps

Run from the repository root `/home/aquabot/VisionFT/SafeDiffusionExp/safediffusionexperiments/`.

Full evaluation:

    python scripts/evaluate.py --num_episodes 50 --num_seeds 50 \
        --methods baseline guidance projection mppi constrained constrained_layered

Expected output: a table with columns for each method showing collision_rate, goal_success, min_V, compute_time. Target: constrained_layered collision_rate < 0.05.

ALM diagnostics:

    python scripts/diagnostic_plots.py

Expected output: 2x2 dashboard showing λ evolution (should increase then plateau), constraint g (should decrease to 0), min-V (should increase), and summary statistics.

## Validation and Acceptance

The work is validated when:
1. `constrained_layered` achieves <5% collision rate across 50x50 evaluation
2. ALM λ converges (diagnostic plot shows plateau, not unbounded growth)
3. Constraint violations g decrease across DDIM steps (corrections accumulate)
4. Goal success rate remains >80% (safety doesn't destroy task performance)
5. All methods produce results — no crashes or NaN values

## Surprises & Discoveries

- Observation: Classifier guidance makes things WORSE (28-34% vs 20% baseline).
  Evidence: Three structural causes identified — no memory across steps, denoiser overwrites corrections, gradient attenuation through dynamics Jacobian. Documented in docs/DESIGN.md.

- Observation: Sign convention V bug caused safety methods to push TOWARD obstacles.
  Evidence: Fixed in `MultiObstacleValue.value()` — now returns `-max_i(V_i)` with negation.

## Decision Log

- Decision: Stay in action space, not state space (Path C deprioritized).
  Rationale: Avoids IDM fragility flagged by Constrained Diffusers reviewers. Dubins inverse dynamics has singularities. Trade gradient quality for robustness.
  Date: pre-existing

- Decision: Layered safety architecture (ALM + verification + projection).
  Rationale: Neither SafeDiffuser nor Constrained Diffusers has fallback. ALM convergence is only asymptotic in ~20 DDIM steps — need hard guarantee via projection.
  Date: pre-existing

- Decision: Use MPPI as baseline, not as contribution.
  Rationale: Standard importance sampling — low novelty. Role in paper: shows filtering alone motivates in-loop constrained sampling.
  Date: pre-existing

## Outcomes & Retrospective

Implementation phase complete. All safety methods coded and integrated into evaluation pipeline. Awaiting full evaluation campaign to validate collision rate targets and generate paper figures.

## Positioning Against Prior Work

### vs Constrained Diffusers (Zhang et al. 2025)

We build on their ALM/PD framework but address reviewer critiques: we use HJ value (not generic constraint) for stronger guarantees, stay in action space (no IDM fragility), add layered fallback (safety doesn't depend on ALM convergence alone), and demonstrate dynamic obstacles.

### vs SafeDiffuser (Xiao et al. 2023)

Their CBFs are local/myopic; our HJ V(x,t) encodes the full BRT. They don't handle dynamic obstacles. Their QP per step is more expensive than our gradient-based ALM update.

### Our Differentiator

The HJ value function serves double duty: constraint function inside the denoising loop AND verifier outside it. This layered design is novel.
