# Experiment Guide

## Prerequisites

```bash
pip install -r requirements.txt
```

Requires: torch, numpy, scipy, matplotlib, gymnasium, tqdm, pyyaml.

## Pipeline (in order)

### 1. Generate Expert Demonstrations

```bash
python scripts/generate_demos.py
```

Creates `demos/` directory with `.npz` files (observations + actions from RRT* planner).

### 2. Train DeepReach Value Function

```bash
python scripts/train_deepreach.py
```

Saves to `checkpoints/deepreach_value.pt`. Trains via self-supervised HJI PDE loss (5000 epochs, ~minutes on GPU). Generates value function contour plot.

### 3. Train Diffusion Policy

```bash
python scripts/train_diffusion.py
```

Saves best checkpoint to `checkpoints/diffusion_policy_best.pt`, final to `checkpoints/diffusion_policy_final.pt`. 200 epochs on demo data. Optional `--safety_lambda` for safety-distilled training.

### 4. Evaluate All Methods

```bash
python scripts/evaluate.py --num_episodes 50 --num_seeds 50 \
    --methods baseline guidance projection mppi constrained constrained_layered
```

Prints comparison table with collision rate, goal success, min-V, compute time. Saves trajectory plots to `results/`.

### 5. ALM Diagnostics (Path B only)

```bash
python scripts/diagnostic_plots.py
```

Generates dashboard: λ evolution, constraint violations, min-V across DDIM steps.

## Environment Quick Test

```bash
python scripts/test_env.py
```

Verifies DubinsCarEnv observation space, action space, and basic rollout. Saves `test_trajectory.png`.

## Expected Baselines

| Method | Collision Rate | Notes |
|--------|---------------|-------|
| Baseline (no safety) | ~20% | Diffusion policy alone |
| Classifier guidance | 28-34% | Broken — structural failure |
| Post-denoise projection | ~8% | Works but outside generative loop |
| MPPI filtering | ≤8% | Should match/beat projection |
| Constrained (ALM) | Target <5% | Main contribution |
| Constrained + layered | Target <5% | ALM + HJ verify + projection fallback |
