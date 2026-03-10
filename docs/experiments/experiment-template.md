# Experiment Template

Use this format for tracking experiments. Experiments are the science — what we hypothesize, test, and learn. For code/architecture changes, use ExecPlans (`docs/exec-plans/plans.md`).

## Lifecycle

1. Write hypothesis and setup → place in `docs/experiments/active/`
2. Run experiment, record results as you go
3. Analyze, decide next steps
4. When done: move to `docs/experiments/completed/`
5. If the experiment reveals an architecture need → create an ExecPlan and cross-reference it

## Template

```
# <Short descriptive title>

## Hypothesis

One sentence: what do we expect to happen and why?

## Motivation

Why are we running this? What previous result or observation led here?

**Related**:
- Enabled by: (link to ExecPlan or prior experiment that made this possible)
- Builds on: (link to prior experiment whose results inform this one)

## Setup

- **Config**: (hyperparameters, which values are being varied)
- **Command**: (exact command to reproduce)
- **Seeds**: (number of seeds, episodes)
- **Baseline**: (what we're comparing against and its known numbers)
- **Control variables**: (what stays fixed)

## Results

Record raw numbers as they come in. Tables, not prose.

| Variant | Collision Rate | Goal Success | Min V | Notes |
|---------|---------------|-------------|-------|-------|
| ... | ... | ... | ... | ... |

## Analysis

What do the results mean? Did they match the hypothesis? If not, why?

## Observations

Unexpected things noticed during the experiment. These may feed into `docs/design-docs/lessons-learned.md`.

- Observation: ...
  Evidence: ...

## Decision

One of:
- **Keep**: This works, adopt it going forward
- **Discard**: Didn't work, record why so we don't retry
- **Modify**: Promising but needs adjustment — describe what to change

## Next Steps

What does this experiment suggest we try next? Link to follow-up experiments or ExecPlans.

- [ ] (next experiment or action)
- **Blocked by**: (link to ExecPlan if architecture change needed)
```
