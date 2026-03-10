# ALM Amplified Correction: Stronger In-Loop Safety

## Hypothesis

With the t=0 bottleneck fixed, increasing ALM correction strength (larger α, more guided steps, inner iterations) will produce meaningful collision reduction from the in-loop ALM alone, before the projection fallback activates.

## Motivation

The previous experiment (`completed/alm-constrained-sampling-v1.md`) found:
1. The ALM mechanism works — corrections are real (+0.005 V/step) and directionally correct
2. But the total improvement (+0.021 over 6 steps) is insufficient to fix violations of magnitude ~0.15
3. Root cause was t=0 bottleneck in soft-min, now fixed
4. Also fixed: in-place autograd bug that silently killed gradients

The correction is too weak, not wrong. This experiment amplifies it.

**Related**:
- Builds on: `completed/alm-constrained-sampling-v1.md`
- Blocked by: `docs/exec-plans/active/fix-t0-softmin-bottleneck.md` (t=0 fix must be applied to all safety methods first)
- Fixes applied so far: t=0 exclusion in constrained_sampler.py, in-place autograd fix

## Setup

### Variants to test

| Variant | α | Guided steps | Inner iters | Notes |
|---------|---|-------------|-------------|-------|
| A (baseline) | 0.5 | last 6 (t≤25) | 1 | Current default, +0.005/step |
| B | 2.0 | last 6 | 1 | 4x step size |
| C | 5.0 | last 6 | 1 | 10x step size |
| D | 2.0 | all 20 | 1 | More steps to accumulate |
| E | 2.0 | last 6 | 3 | Multiple corrections per DDIM step |

### Pre-checks before full eval

For each variant, first run `harness_alm_debug.py` to verify:
- [ ] Future V_delta per step (target: >0.01)
- [ ] Total V improvement over all guided steps (target: enough to cross V=0)
- [ ] No divergence or NaN

### Full eval (after identifying best variant)

    python scripts/evaluate.py --num_episodes 50 --num_seeds 50 \
        --methods baseline projection constrained constrained_layered \
        --alm_alpha <best> --device cpu

### Also check

- [ ] Does `projection.py` include t=0 in its soft-min? If so, fix and re-evaluate — projection may improve too.

## Results

*Pending.*

## Analysis

*Pending.*

Key questions:
1. Does larger α cause ALM to push x0 off the learned manifold (denoiser fight)?
2. Is there a sweet spot where V improvement is significant but trajectory quality is maintained?
3. With the t=0 fix, does constrained_layered now genuinely outperform projection-only?

## Decision

*Pending.*

## Next Steps

- [ ] Run harness on variants A-E
- [ ] Check projection.py for t=0 issue
- [ ] Full eval on best variant
- [ ] Update diagnostic plots
