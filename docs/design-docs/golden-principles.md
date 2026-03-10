# Golden Principles

High-level philosophies for how we write code in this repo. These survive any rewrite — they're about how we think, not specific implementation details. Enforced by `scripts/lint_principles.py`.

For specific violations and fix status, see `docs/exec-plans/tech-debt-tracker.md`.

---

## 1. One Fact, One Place

If a value, pattern, or decision appears in more than one file, it must have a single source of truth. Constants live in `config.py`. Shared logic lives in shared utilities. When you change something, you should only need to change it once.

## 2. Centralize, Don't Duplicate

Prefer shared utility functions over hand-rolled helpers. If you see the same 5-line pattern in 3 files, that's a function waiting to be extracted. Agents replicate what they see — duplicated patterns breed more duplicated patterns.

## 3. Validate at Boundaries, Not Everywhere

Don't probe data "YOLO-style." Assert expected shapes, types, and ranges at module boundaries — where data enters from outside. Error messages should tell the caller exactly what went wrong and how to fix it. Internal code can trust what the boundary already checked.

## 4. Consistent Interfaces

Components that do the same kind of work should look the same from the outside. Same constructor patterns, same method signatures, same return types. An agent (or human) adding a new component should be able to pattern-match from any existing one and get it right.

## 5. Unambiguous Names

Every variable name should tell you what it is without context. If a name could refer to two different things (e.g., `model` could be the policy or the value function), it's the wrong name. Pick one canonical name per concept and use it everywhere.

## 6. Fail Loud, Not Silent

If something goes wrong — a safety method doesn't improve safety, a computation produces NaN, a fallback activates — log it. Silent failures compound. An agent debugging a problem needs signal, not silence.
