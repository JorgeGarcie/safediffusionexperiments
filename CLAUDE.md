# Safe Diffusion Policy — Agent Guide

This is a research codebase for safe trajectory generation using diffusion models + Hamilton-Jacobi reachability. The robot is a Dubins car navigating around dynamic circular obstacles.

## Repository Map

```
CLAUDE.md                 This file — start here
ARCHITECTURE.md           Top-level module map and data flow
config.py                 Single source of truth for all shared constants

models/                   Neural network models
  diffusion_policy.py       DDPM/DDIM action-chunk generation (obs → H×2 actions)
  deepreach_value.py        HJ value function V(x,t) via SIREN; MultiObstacleValue
  siren.py                  Sinusoidal representation network for PDE solving

safety/                   Safety methods (all use dynamics.py rollout + value function)
  dynamics.py               Differentiable Dubins forward rollout + safety evaluation
  classifier_guidance.py    Per-step ∇V guidance (BROKEN — see docs/design-docs/design.md)
  constrained_sampler.py    ALM constrained sampling with dual variable memory (main contribution)
  projection.py             Post-hoc gradient ascent on V (fallback, ~8% collision)
  mppi_filter.py            Sample-and-filter baseline

scripts/                  Entry points and tooling
  train_diffusion.py        Train diffusion policy on expert demos
  train_deepreach.py        Train DeepReach value function (self-supervised HJI PDE)
  generate_demos.py         Generate expert demos via RRT* + proportional fallback
  evaluate.py               Compare all safety methods head-to-head
  diagnostic_plots.py       ALM diagnostics (λ evolution, constraint violations)
  lint_principles.py        Golden principles linter — run after writing code

docs/                     Deep context (organized by type)
  design-docs/              Design decisions, golden principles, lessons learned
  exec-plans/               Architecture/code changes (active/ and completed/)
  experiments/              Science — hypotheses, results, analysis (active/ and completed/)
  references/               Paper summaries, external docs
  getting-started.md        How to run the full pipeline
  quality-score.md          Module-by-module quality grades
```

## Key Concepts

- **V(x,t)**: HJ reachability value. V > 0 = safe, V ≤ 0 = inside backward reachable tube. Defined in `models/deepreach_value.py`.
- **MultiObstacleValue**: Composes per-obstacle V via `value() = -max_i(V_i)`. Conservative: unsafe if ANY obstacle is unsafe.
- **Forward rollout**: `safety/dynamics.py:forward_rollout()` — maps (state, actions) → trajectory. Fully differentiable.
- **Layered safety**: ALM in-loop → HJ verification → projection fallback. See `safety/constrained_sampler.py`.
- **Action space**: 2D continuous (velocity v, angular velocity ω). Horizon H=16, execute first 4 (receding horizon).

## Conventions

- Safety methods live in `safety/`, each as a class with a `sample()` method returning `(actions, info_dict)`.
- Shared constants live in `config.py` — never hardcode magic numbers in module files.
- Use `policy` for DiffusionPolicy, `value_fn` for MultiObstacleValue, `robot_state` for (x, y, θ).
- Checkpoints: `checkpoints/diffusion_policy_best.pt`, `checkpoints/deepreach_value.pt`.

## Golden Principles (MUST FOLLOW)

Read `docs/design-docs/golden-principles.md` before writing code. Summary:

1. **One fact, one place** — constants in `config.py`, shared logic in shared utilities
2. **Centralize, don't duplicate** — extract repeated patterns into functions
3. **Validate at boundaries** — assert shapes/types where data enters a module
4. **Consistent interfaces** — same kind of component, same signatures
5. **Unambiguous names** — `policy`, `value_fn`, `robot_state`, not `model` or `state`
6. **Fail loud, not silent** — log warnings when things go wrong

After writing code, run: `python scripts/lint_principles.py`

## ExecPlans (Architecture Changes)

For code/architecture changes, use an ExecPlan per `docs/exec-plans/plans.md`. Store active plans in `docs/exec-plans/active/`, move to `completed/` when done.

## Experiments (Science)

For hypotheses, ablations, and evaluation campaigns, use an experiment doc per `docs/experiments/experiment-template.md`. Store in `docs/experiments/active/`, move to `completed/` when done. Cross-reference ExecPlans when experiments need architecture changes.

## Deeper Context

| Topic | File |
|-------|------|
| Architecture & data flow | `ARCHITECTURE.md` |
| Design decisions & rationale | `docs/design-docs/design.md` |
| Golden principles | `docs/design-docs/golden-principles.md` |
| Lessons learned (principle candidates) | `docs/design-docs/lessons-learned.md` |
| How to run the pipeline | `docs/getting-started.md` |
| Quality grades per module | `docs/quality-score.md` |
| Tech debt & violations | `docs/exec-plans/tech-debt-tracker.md` |
| ExecPlan template | `docs/exec-plans/plans.md` |
| Experiment template | `docs/experiments/experiment-template.md` |
| Current experiment | `docs/experiments/active/alm-amplified-correction.md` |
| Prior experiment (completed) | `docs/experiments/completed/alm-constrained-sampling-v1.md` |
