# Design Decisions

## Why Action-Space Diffusion (Not State-Space)

We generate actions directly, not states. This avoids needing an inverse dynamics model (IDM), which Constrained Diffusers reviewers flagged as fragile (25% IDM error degrades results). Dubins inverse dynamics has singularities at cos(θ)≈0. Staying in action space sidesteps this entirely.

**Tradeoff**: Safety constraints live in state space, so we must forward-rollout actions through dynamics to evaluate V. This creates a long Jacobian chain that attenuates gradients — one reason classifier guidance fails.

## Why HJ Reachability (Not CBFs)

Hamilton-Jacobi value functions encode the full backward reachable tube (BRT) — they know about *inevitable* collisions, not just current proximity. CBFs (as in SafeDiffuser) are local and myopic.

Additionally, our DeepReach V(x,t) handles time-varying constraints natively via the time argument, enabling dynamic obstacle avoidance without retraining per scenario. The relative-state formulation generalizes across obstacle configurations.

## Why Classifier Guidance Fails (Structural)

Documented empirically: classifier guidance produces 28-34% collision (worse than baseline 20%). Three structural reasons:

1. **No memory across steps**: Each DDIM step recomputes x0_pred via Tweedie from scratch. Safety correction at step k is not carried into step k+1.
2. **Denoiser overwrites corrections**: Guidance pushes x0 off the learned manifold. The noise network interprets this as anomalous and pulls back to the (unsafe) prior.
3. **Gradient attenuation**: V lives in state space, diffusion in action space. The 16-step forward dynamics Jacobian chain attenuates the gradient signal.

These are documented failure modes in SafeDiffuser (Xiao et al. 2023) and Constrained Diffusers (Zhang et al. 2025). This failure motivates our ALM approach.

## Layered Safety Architecture (Our Contribution)

Neither SafeDiffuser nor Constrained Diffusers has this. Our design:

1. **In-loop**: ALM constrained sampling — dual variable λ accumulates constraint memory across DDIM steps
2. **Post-loop**: HJ verification — check V along final trajectory
3. **Fallback**: If V < 0 anywhere, apply projection (proven at ~8% collision)

Safety doesn't depend solely on ALM convergence (Constrained Diffusers' weakness) or on CBF global validity (SafeDiffuser's assumption).

## Sign Convention

V > 0 means safe. V ≤ 0 means inside the BRT (inevitable collision within time horizon).

`MultiObstacleValue.value()` returns `-max_i(V_i)` — this was a sign bug that was fixed. The negation ensures the conservative composition: if ANY obstacle makes V ≤ 0, the overall value is unsafe.

## Key Hyperparameters

| Parameter | Value | Location | Notes |
|-----------|-------|----------|-------|
| Diffusion steps | 100 | diffusion_policy.py | Beta schedule: linear 1e-4 → 0.02 |
| DDIM steps | 20 | evaluate.py | Faster inference, ~same quality |
| Horizon H | 16 | diffusion_policy.py | Execute first 4 (receding horizon) |
| Collision radius | 0.7 | deepreach_value.py | Robot + obstacle combined |
| ALM ρ | 1.0 | constrained_sampler.py | Penalty aggressiveness |
| ALM α | 0.5 | constrained_sampler.py | Gradient step size |
| MPPI samples | 64 | mppi_filter.py | Parallel batch on GPU |
| MPPI temperature | 10.0 | mppi_filter.py | Higher = more exploitative |
| Projection margin | 0.05 | projection.py | Safety buffer above V=0 |
