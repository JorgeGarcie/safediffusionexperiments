# Quality Score

Tracks codebase health per module. Updated after each cleanup scan. Grades: A (clean), B (minor issues), C (needs work), D (significant debt).

Last updated: 2026-03-09

## Module Grades

| Module | Grade | Issues | Notes |
|--------|-------|--------|-------|
| `models/diffusion_policy.py` | B | Magic clamp bounds, unused `alpha` variable in sample_ddpm | Core logic solid |
| `models/deepreach_value.py` | B | Hardcoded collision_radius default, missing shape assertions | HJI loss well-structured |
| `models/siren.py` | A | Clean, self-contained | No issues |
| `safety/dynamics.py` | B | No shape assertions on inputs, duplicated in env/rrt | Central dependency — high leverage fix |
| `safety/classifier_guidance.py` | C | Duplicated soft-min, duplicated action clamp, hardcoded bounds | Known broken method, low priority |
| `safety/constrained_sampler.py` | B | Duplicated soft-min, inconsistent obstacle_positions handling | Main contribution — worth cleaning |
| `safety/projection.py` | B | Duplicated soft-min, `threshold` vs `safety_margin` naming | Used as fallback — important |
| `safety/mppi_filter.py` | B | Duplicated obstacle expansion, inconsistent interface | Baseline method |
| `scripts/evaluate.py` | C | Magic indices for obs parsing, inconsistent value_fn loading, `forward_rollout` imported unused | Main evaluation entry — high visibility |
| `scripts/train_diffusion.py` | C | Magic indices `obs[:, 5:11]`, hardcoded 3-obstacle assumption, mixed weights_only | Training entry — should be robust |
| `scripts/train_deepreach.py` | B | Hardcoded training params, no config file | Self-contained, runs rarely |
| `scripts/generate_demos.py` | B | Depends on rrt_star.py which duplicates dynamics | |
| `scripts/diagnostic_plots.py` | B | Unused `defaultdict` import | |
| `config.py` | D | Does not exist yet | Highest priority creation |

## Top 5 Fixes by Leverage

1. **Create `config.py`** — eliminates 25+ magic numbers, gives agents one place to look for all tuning knobs
2. **Add shape assertions to `dynamics.py`** — catches errors at the boundary where all safety methods call in
3. **Extract soft-min utility** — removes 4 duplicate copies, one fix propagates everywhere
4. **Standardize checkpoint loading** — one function, consistent `weights_only` flag
5. **Add obs parsing utility** — replace magic indices `obs[:, 5:11].reshape(B, 3, 2)` with named extraction
