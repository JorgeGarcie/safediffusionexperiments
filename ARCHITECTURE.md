# Architecture

## Data Flow

```
Expert Demos (.npz)
    │
    ▼
[generate_demos.py] ── RRT* planner + proportional controller
    │
    ▼
[train_diffusion.py] ── trains DiffusionPolicy (optional: safety loss via frozen DeepReachValue)
    │
    ▼
DiffusionPolicy ── DDPM/DDIM noise prediction → action chunks (B, H, 2)
    │
    ├──► [Safety Methods] ── each wraps DiffusionPolicy + MultiObstacleValue
    │      ├─ ClassifierGuidance   (per-step ∇V on x0_pred — BROKEN, see DESIGN.md)
    │      ├─ ConstrainedSampler   (ALM dual variables + layered fallback — MAIN)
    │      ├─ SafetyProjection     (post-hoc gradient ascent — FALLBACK)
    │      └─ MPPIFilter           (sample M, weight by min-V — BASELINE)
    │
    ▼
[evaluate.py] ── receding horizon control in DubinsCarEnv
    │                execute 4 of 16 planned steps, re-plan
    ▼
Metrics: collision rate, goal success, min-V, compute time
```

## Module Dependency Graph

```
models/siren.py          ← no internal deps
models/deepreach_value.py ← models/siren.py
models/diffusion_policy.py ← no internal deps

safety/dynamics.py        ← no internal deps (pure Dubins math)
safety/projection.py      ← dynamics, deepreach_value
safety/classifier_guidance.py ← dynamics, deepreach_value, diffusion_policy
safety/constrained_sampler.py ← dynamics, deepreach_value, diffusion_policy, projection
safety/mppi_filter.py     ← dynamics, deepreach_value, diffusion_policy, projection

scripts/* ← models/*, safety/*
```

**Rule**: `models/` never imports from `safety/`. `safety/` imports from `models/`. `scripts/` imports from both. All modules import shared constants from `config.py`.

## Key Integration Points

### DiffusionPolicy ↔ Safety Methods

All safety methods use `DiffusionPolicy.predict_x0()` (Tweedie formula) to get clean trajectory estimates at each DDIM step, then modify x0 before continuing the reverse process.

### Forward Rollout (dynamics.py)

Central to all safety methods. Maps `(state, actions) → trajectory` via Dubins kinematics:
- dx/dt = v·cos(θ), dy/dt = v·sin(θ), dθ/dt = ω
- Fully differentiable (no in-place ops) for gradient-based safety.

### Value Function Composition

`MultiObstacleValue` wraps a single `DeepReachValue` and evaluates it per-obstacle in relative coordinates. Returns conservative (min across obstacles) safety value.

### Receding Horizon (evaluate.py)

Policy generates H=16 action steps. Environment executes first 4. Re-plan with updated state. This simulates deployment — safety must hold across re-planning boundaries.
