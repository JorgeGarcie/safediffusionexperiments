# Fix t=0 soft-min bottleneck in gradient-based safety methods

This ExecPlan is a living document maintained per docs/exec-plans/plans.md.

## Purpose / Big Picture

All gradient-based safety methods (constrained_sampler, classifier_guidance, projection) use soft-min over trajectory waypoints to focus gradient on the most unsafe point. This includes t=0 (the initial state), which actions cannot change. When t=0 is the bottleneck, gradient signal for actionable waypoints (t=1..H) is starved. Fixing this unblocks in-loop ALM correction.

After this change: the ALM constrained sampler produces measurable V improvement (+0.005/step) at future waypoints. Before: zero improvement.

## Progress

- [x] (2026-03-09) Diagnosed root cause via `harness_v_landscape.py` and `harness_alm_debug.py`
- [x] (2026-03-09) Fixed `safety/constrained_sampler.py` — `values[:, 1:]` in ALM soft-min
- [x] (2026-03-09) Fixed `safety/classifier_guidance.py` — `values[:, 1:]` in guidance soft-min
- [x] (2026-03-09) Fixed `safety/projection.py` — `values[:, 1:]` in gradient soft-min, stopping criterion keeps full values
- [x] (2026-03-09) Smoke test: all methods run, no errors, projection 0% collision on 5 episodes

## Context and Orientation

The soft-min pattern appears in three files:

1. `safety/constrained_sampler.py:_compute_alm_gradient()` — FIXED: `values_future = values[:, 1:]`
2. `safety/classifier_guidance.py:_compute_x0_safety_gradient()` — uses `values` (all waypoints)
3. `safety/projection.py:project()` — uses `values` (all waypoints)

All three use `evaluate_safety_along_trajectory()` which returns `(B, H+1)` values including t=0.

Note: projection may legitimately want to include t=0 for its *stopping criterion* (is the full trajectory safe?) even if it excludes t=0 from the gradient computation. Need to think about this.

## Plan of Work

For each file:
1. In the gradient computation, slice `values[:, 1:]` before soft-min
2. Keep the full `values` for any safety checks / stopping criteria
3. Verify with harness that gradient is nonzero and directionally correct

## Concrete Steps

1. Edit `safety/classifier_guidance.py:_compute_x0_safety_gradient()`:
   - Change `weights = torch.softmax(-values / temperature, dim=1)` to use `values[:, 1:]`

2. Check `safety/projection.py:project()`:
   - The gradient computation uses soft-min over `values`
   - The stopping criterion uses `min_val.min()` (all waypoints)
   - Fix: gradient uses `values[:, 1:]`, stopping criterion keeps full `values`

3. Run: `python scripts/harness_alm_debug.py` — verify future V_delta > 0
4. Run: `python scripts/evaluate.py --num_episodes 10 --num_seeds 10 --methods baseline projection constrained constrained_layered` — smoke test

## Validation and Acceptance

- `harness_alm_debug.py` shows `future_V_delta > 0` at every guided step (currently +0.005)
- No `RuntimeError` from autograd in any safety method
- `evaluate.py` runs all methods without error

## Surprises & Discoveries

- The same t=0 issue likely affects all papers that use min-V-along-trajectory as a gradient target in action-space diffusion. This could be a contribution worth mentioning.

## Decision Log

- Decision: Exclude t=0 from gradient soft-min only, not from safety checks
  Rationale: The stopping criterion should still check full trajectory safety. Only the gradient computation needs to exclude the uncontrollable initial state.
  Date: 2026-03-09

## Outcomes & Retrospective

*In progress.*
