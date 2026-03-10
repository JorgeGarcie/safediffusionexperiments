# Tech Debt Tracker

Living document. Tracks specific violations of Golden Principles and their fix status. Updated after each cleanup run of `python scripts/lint_principles.py`.

Last scan: 2026-03-09 — **0 violations** (down from 67)

---

## Completed Fixes

### P1: Magic Numbers — DONE (39 → 0)

All shared constants migrated to `config.py` and imported across 14 files.

- [x] ACTION_CLAMP = 3.0 — replaced in diffusion_policy.py, deepreach_value.py, classifier_guidance.py, constrained_sampler.py, train_diffusion.py
- [x] COLLISION_RADIUS = 0.7 — replaced in deepreach_value.py, evaluate.py, train_deepreach.py, train_diffusion.py
- [x] DUBINS_DT = 0.05 — replaced in dynamics.py, classifier_guidance.py, constrained_sampler.py, mppi_filter.py, projection.py, dubins_env.py, rrt_star.py, train_diffusion.py
- [x] SAFETY_MARGIN = 0.05 — replaced in projection.py, evaluate.py, train_diffusion.py, diagnostic_plots.py, harness_alm_debug.py
- [x] SOFTMIN_TEMPERATURE = 0.1 — replaced in classifier_guidance.py, constrained_sampler.py, projection.py

### P2: Duplicated Logic — PARTIAL (4 → 0 for soft-min, others remain)

- [x] Soft-min safety weighting — extracted `soft_min_safety()` to `safety/dynamics.py`, replaced in classifier_guidance.py, projection.py, train_diffusion.py
- [x] mppi_filter.py intentionally skipped — its softmax is MPPI importance weighting (positive temperature), not the same pattern

### P3: Boundary Validation — DONE (2 → 0)

- [x] `safety/dynamics.py:forward_rollout()` — shape assertions added for state (B, 3) and actions (B, H, 2)
- [x] `safety/dynamics.py:evaluate_safety_along_trajectory()` — shape assertion added for trajectory (B, T, 3)

### P4: Checkpoint Loading — DONE (2 → 0)

- [x] `scripts/evaluate.py` — changed to `weights_only=True`
- [x] `scripts/train_diffusion.py` — changed to `weights_only=True`

### Dead Code — DONE (20 → 0)

- [x] Re-exports in `__init__.py` files marked with `# noqa: re-export` (envs, models, safety)
- [x] Unused imports removed: `Optional` (3 files), `nn` (classifier_guidance), `List` (constrained_sampler), `defaultdict` (2 files), `forward_rollout` (evaluate.py), `tqdm` (train_diffusion), `DiffusionPolicy`/`DeepReachValue`/`forward_rollout`/`evaluate_safety_along_trajectory` (diagnostic_plots.py)

---

## Remaining Debt (not caught by linter — manual tracking)

### P2: Forward rollout + evaluate safety — 4 copies

Same denormalize → clamp → rollout → evaluate_safety sequence in:

- [ ] `safety/classifier_guidance.py`
- [ ] `safety/constrained_sampler.py`
- [ ] `safety/mppi_filter.py`
- [ ] `safety/projection.py`

**Fix**: Extract `rollout_and_evaluate()` helper to `safety/dynamics.py`.
**Priority**: Medium — pattern is stable but a bug fix would need 4 edits.

### P2: Obstacle position expansion — 4 copies

- [ ] `safety/classifier_guidance.py`
- [ ] `safety/constrained_sampler.py`
- [ ] `safety/mppi_filter.py`
- [ ] `safety/dynamics.py`

**Fix**: Extract `ensure_batch_obstacles(obstacle_positions, batch_size)` to `safety/dynamics.py`.
**Priority**: Low — simple pattern, unlikely to have bugs.

### P2: Dubins dynamics — 3 independent implementations

- [ ] `safety/dynamics.py` — PyTorch differentiable (reference implementation)
- [ ] `envs/dubins_env.py` — NumPy in env.step()
- [ ] `planning/rrt_star.py` — NumPy in _forward_simulate()

**Fix**: Low priority. Different frameworks (torch vs numpy) make full unification impractical. Documented that `dynamics.py` is the reference.

---

## Priority Order (remaining)

1. **Extract rollout+evaluate helper** — 4 duplicate blocks, medium leverage
2. **Extract obstacle expansion helper** — 4 copies, low leverage
3. **Dubins dynamics unification** — 3 implementations, low priority (framework mismatch)
