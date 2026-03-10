# Execution Plans (ExecPlans)

This document describes how to write and use execution plans in this repository. ExecPlans are living design documents that enable an agent (or a novice human) to implement a feature end-to-end from a single file.

## When to Use

Use an ExecPlan for any work that involves:
- Multi-step implementation across multiple files
- Significant refactors or new safety methods
- Experiment campaigns with multiple ablations
- Any task expected to take more than ~30 minutes of implementation

## Where to Store

- Active plans: `docs/plans/<descriptive-name>.md`
- Reference the plan from CLAUDE.md if it represents ongoing work

## Requirements

Every ExecPlan must be:
- **Self-contained**: A novice with only this file and the repo can succeed
- **Living**: Updated as work proceeds — progress, decisions, and surprises are recorded
- **Outcome-focused**: Defines observable behavior, not just code changes
- **Idempotent**: Steps can be re-run safely

## Required Sections

Every ExecPlan must contain these living-document sections, kept up to date throughout:

1. **Purpose / Big Picture** — What someone gains after this change, how to verify it works
2. **Progress** — Checkbox list of granular steps with timestamps
3. **Context and Orientation** — Current repo state relevant to this task, key file paths
4. **Plan of Work** — Prose description of edits, file by file
5. **Concrete Steps** — Exact commands, expected outputs
6. **Validation and Acceptance** — How to prove the change works (specific inputs → outputs)
7. **Surprises & Discoveries** — Unexpected behaviors, bugs, insights found during implementation
8. **Decision Log** — Every design decision with rationale and date
9. **Outcomes & Retrospective** — Summary at milestones or completion

## Skeleton

```
# <Short, action-oriented description>

This ExecPlan is a living document maintained per docs/exec-plans/plans.md.

## Purpose / Big Picture

What someone gains after this change. How they can see it working.

## Progress

- [x] (YYYY-MM-DD HH:MMZ) Completed step description
- [ ] Next step description

## Context and Orientation

Current state. Key files by full path. Define non-obvious terms.

## Plan of Work

Prose: sequence of edits. Name files, functions, what to change.

## Concrete Steps

Exact commands, working directory, expected output.

## Validation and Acceptance

Behavior-based: "run X, expect Y". Not "added struct Z".

## Surprises & Discoveries

- Observation: ...
  Evidence: ...

## Decision Log

- Decision: ...
  Rationale: ...
  Date: ...

## Outcomes & Retrospective

What was achieved, what remains, lessons learned.
```

## Guidelines

- Write in prose, not bullet-point soup. Checklists only in Progress.
- Define every term of art or don't use it.
- Name files with full repo-relative paths.
- Include expected command outputs so the reader can tell success from failure.
- When you change course, document why in the Decision Log.
- Milestones should be independently verifiable.
