# Lessons Learned

Observations from working with agents on this codebase. When a pattern proves useful across multiple sessions, promote it to `GOLDEN_PRINCIPLES.md`.

**Promotion criteria**: The lesson has been validated across at least 3 separate tasks or sessions, and encoding it as a principle would have prevented a real problem.

---

## (2026-03-09) In-place ops silently break autograd under try/except

**Context**: Debugging why ALM constrained sampler had zero effect on safety (V_delta = 0 at every step).
**Observation**: `actions_clamped[..., 0] = torch.clamp(...)` is an in-place op on a tensor view. This invalidates the autograd graph, causing `torch.autograd.grad()` to throw `RuntimeError`. The `try/except RuntimeError: pass` in the sampling loop silently caught this, making the ALM correction a no-op. Same bug existed in `classifier_guidance.py`. Fix: use `torch.stack([v_clamped, w_clamped], dim=-1)` instead.
**Lesson**: (1) Never use in-place slice assignment (`tensor[..., i] = ...`) in any `@torch.enable_grad()` codepath. Always construct new tensors via `torch.stack` or `torch.cat`. (2) Never use bare `except RuntimeError: pass` in gradient code — it hides exactly this class of bug. At minimum, log a warning (GP#6: fail loud).
**Status**: observation — validated in 2 files (constrained_sampler.py, classifier_guidance.py)

## (2026-03-09) t=0 bottleneck masquerades as gradient attenuation

**Context**: ALM constrained sampling showed zero V_delta despite nonzero correction. Initially diagnosed as "gradient attenuation through the 16-step dynamics chain."
**Observation**: The real cause was the soft-min (temperature=0.1) focusing all gradient weight on t=0 — the initial state, which no action can change. After excluding t=0 from the soft-min, the gradient is small (~0.001-0.008) but real and directionally correct, producing +0.005 V improvement per DDIM step on future waypoints.
**Lesson**: When a gradient appears to be zero, check whether the bottleneck is controllable before blaming the chain. Soft-min with low temperature is especially dangerous — it puts nearly all weight on one element. If that element is uncontrollable (like an initial condition), the gradient signal for all controllable elements is starved.
**Status**: observation — validated in constrained_sampler.py, likely same issue in classifier_guidance.py and projection.py

## (2026-03-09) Diagnostic harness before tuning

**Context**: Initial diagnostics (diagnostic_plots.py) tested only initial planning calls on easy seeds. This showed ALM never activating, which we misinterpreted as "trajectory already safe." The real issue was that the autograd bug made ALM silently fail.
**Observation**: A targeted debug harness (harness_alm_debug.py) with per-step instrumentation revealed the true root cause in one run. The diagnostic sweep across 9 hyperparameter combos gave no actionable signal.
**Lesson**: Before tuning hyperparameters, build a harness that answers "is this method doing anything at all?" Check: (1) does the gradient have meaningful magnitude, (2) does the correction actually change the output, (3) does the change persist. Sweeping hyperparameters on a broken method wastes time.
**Status**: observation
