# Tech Debt Tracker

Living document. Tracks specific violations of Golden Principles and their fix status. Updated after each cleanup run of `python scripts/lint_principles.py`.

Last scan: 2026-03-09 — **67 violations**

---

## P1: Magic Numbers (39 violations)

Constants hardcoded across multiple files instead of imported from `config.py`.

### ACTION_CLAMP = 3.0 (14 occurrences)

`-3.0` / `3.0` used as clamp bounds in normalized action space.

- [ ] `models/diffusion_policy.py:316`
- [ ] `models/deepreach_value.py:323` (x2)
- [ ] `safety/classifier_guidance.py:174, 189, 233, 248` (x8)
- [ ] `safety/constrained_sampler.py:193, 210` (x4)
- [ ] `scripts/train_diffusion.py:151, 193` (x4)

### COLLISION_RADIUS = 0.7 (3 occurrences)

- [ ] `models/deepreach_value.py:91` — default param
- [ ] `scripts/evaluate.py:71`
- [ ] `scripts/train_deepreach.py:77`
- [ ] `scripts/train_diffusion.py:86`

### DUBINS_DT / SAFETY_MARGIN = 0.05 (12 occurrences)

Some are `dt=0.05` (timestep), some are `safety_margin=0.05`. Context-dependent.

- [ ] `safety/dynamics.py:14, 58` — dt
- [ ] `safety/classifier_guidance.py:39` — dt
- [ ] `safety/constrained_sampler.py:47` — dt
- [ ] `safety/mppi_filter.py:36` — dt
- [ ] `safety/projection.py:32, 35` — safety_margin
- [ ] `scripts/train_diffusion.py:100, 105, 371` — mixed
- [ ] `scripts/diagnostic_plots.py:35`
- [ ] `scripts/evaluate.py:360`
- [ ] `envs/dubins_env.py:22, 225` — dt

### SOFTMIN_TEMPERATURE = 0.1 (tracked under P2)

---

## P2: Duplicated Logic (4+ patterns)

### Soft-min safety weighting — 4 copies

```python
temperature = 0.1
weights = torch.softmax(-values / temperature, dim=1)
weighted_value = (weights * values).sum(dim=1)
```

- [ ] `safety/classifier_guidance.py:103`
- [ ] `safety/projection.py:119`
- [ ] `safety/mppi_filter.py:117`
- [ ] `scripts/train_diffusion.py:180`

**Fix**: Extract `soft_min_safety(values, temperature)` to `safety/dynamics.py`.

### Forward rollout + evaluate safety — 4 copies

Same 7-line sequence: denormalize → clamp → rollout → evaluate_safety.

- [ ] `safety/classifier_guidance.py:84-99`
- [ ] `safety/constrained_sampler.py:99-114`
- [ ] `safety/mppi_filter.py:101-109`
- [ ] `safety/projection.py:97-104`

**Fix**: Extract `rollout_and_evaluate(policy, x0_pred, robot_state, obstacles, value_fn)` helper.

### Obstacle position expansion — 4 copies

- [ ] `safety/classifier_guidance.py:157-158`
- [ ] `safety/constrained_sampler.py:167-170`
- [ ] `safety/mppi_filter.py:90-92`
- [ ] `safety/dynamics.py:77-80`

**Fix**: Single `ensure_batch_obstacles(obstacle_positions, batch_size)` in `safety/dynamics.py`.

### Dubins dynamics — 3 independent implementations

- [ ] `safety/dynamics.py` — PyTorch differentiable
- [ ] `envs/dubins_env.py` — NumPy in env.step()
- [ ] `planning/rrt_star.py` — NumPy in _forward_simulate()

**Fix**: Low priority. Different frameworks (torch vs numpy) make unification hard. Document that `dynamics.py` is the reference implementation.

---

## P3: Boundary Validation (2 violations)

- [ ] `safety/dynamics.py:forward_rollout()` — no shape assertions
- [ ] `safety/dynamics.py:evaluate_safety_along_trajectory()` — no shape assertions

**Fix**: Add assert statements at function entry. These are the two most-called functions in the safety pipeline.

---

## P4: Checkpoint Loading (2 violations)

- [ ] `scripts/evaluate.py:50` — `weights_only=False`
- [ ] `scripts/train_diffusion.py:227` — `weights_only=False`

**Fix**: Change to `weights_only=True`. If checkpoint contains non-tensor data (action_mean/std), save those separately or restructure.

---

## Dead Code (20 violations)

### Re-exports (not actual dead code — suppress)

These are `__init__.py` re-exports. Mark with `# noqa: re-export`.

- [ ] `envs/__init__.py:1` — DubinsCarEnv
- [ ] `models/__init__.py:1-3` — DiffusionPolicy, DeepReachValue, MultiObstacleValue, SIREN
- [ ] `safety/__init__.py:1-2` — ClassifierGuidance, SafetyProjection

### Actually unused imports

- [ ] `models/deepreach_value.py:16` — `Optional`
- [ ] `models/siren.py:13` — `Optional`
- [ ] `safety/classifier_guidance.py:15` — `nn`
- [ ] `safety/constrained_sampler.py:18` — `List`
- [ ] `safety/projection.py:11` — `Optional`
- [ ] `scripts/diagnostic_plots.py:16` — `defaultdict`
- [ ] `scripts/diagnostic_plots.py:22-23, 26` — `DiffusionPolicy`, `DeepReachValue`, `forward_rollout`, `evaluate_safety_along_trajectory`
- [ ] `scripts/evaluate.py:28` — `defaultdict`
- [ ] `scripts/evaluate.py:44` — `forward_rollout`
- [ ] `scripts/train_diffusion.py:19` — `tqdm`

---

## Priority Order

1. **Create `config.py` imports** — highest leverage, fixes 39 violations at once
2. **Extract soft-min utility** — fixes 4 duplicates, prevents future copy-paste
3. **Add shape assertions to dynamics.py** — catches bugs at the most-used boundary
4. **Fix checkpoint loading** — 2 violations, quick fix
5. **Remove unused imports** — 11 violations, mechanical cleanup
6. **Extract rollout+evaluate helper** — reduces 4 copy-paste blocks
7. **Standardize obstacle expansion** — 4 copies → 1 utility
