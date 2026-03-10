"""
Garbage Collection / Golden Principles Linter

Scans the codebase for violations of docs/GOLDEN_PRINCIPLES.md.
Run on a regular cadence to catch drift before it compounds.

Usage:
    python scripts/lint_principles.py           # Report only
    python scripts/lint_principles.py --strict   # Exit 1 on violations (for CI)

Designed to be run by agents as a self-check after generating code.
Error messages are written as remediation instructions so agents can fix violations directly.
"""

import argparse
import ast
import os
import sys
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parent.parent
PYTHON_FILES = sorted(ROOT.glob("**/*.py"))
# Exclude this lint script itself and __pycache__
PYTHON_FILES = [f for f in PYTHON_FILES if "__pycache__" not in str(f) and f.name != "lint_principles.py"]


class Violation:
    def __init__(self, file, line, principle, message, fix):
        self.file = file
        self.line = line
        self.principle = principle
        self.message = message
        self.fix = fix

    def __str__(self):
        rel = self.file.relative_to(ROOT)
        return (
            f"  {rel}:{self.line} — [{self.principle}] {self.message}\n"
            f"    FIX: {self.fix}"
        )


def check_magic_numbers(files):
    """Principle #1: No scattered magic numbers. Check for known offenders."""
    violations = []

    # Known magic numbers that should come from config.py
    suspects = {
        "3.0": ("ACTION_CLAMP", "Clamp bound should use config.ACTION_CLAMP"),
        "-3.0": ("ACTION_CLAMP", "Clamp bound should use -config.ACTION_CLAMP"),
        "0.7": ("COLLISION_RADIUS", "Collision radius should use config.COLLISION_RADIUS"),
        "0.05": ("SAFETY_MARGIN / DT", "Could be config.SAFETY_MARGIN or config.DUBINS_DT — check context"),
    }

    for f in files:
        if f.name == "config.py":
            continue
        try:
            content = f.read_text()
            lines = content.split("\n")
        except Exception:
            continue

        in_docstring = False
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            # Track multi-line docstrings
            if '"""' in stripped or "'''" in stripped:
                quote = '"""' if '"""' in stripped else "'''"
                count_quotes = stripped.count(quote)
                if count_quotes == 1:
                    in_docstring = not in_docstring
                    continue
                # Opening and closing on same line — skip this line
                continue
            if in_docstring:
                continue
            if stripped.startswith("#"):
                continue
            if "noqa" in stripped:
                continue
            for magic, (const_name, desc) in suspects.items():
                # Look for the number as a standalone float literal (not inside a string)
                import re
                # Match float literals like 3.0, -3.0, 0.7, 0.05
                pattern = rf'(?<!["\w])[-]?{re.escape(magic)}(?!["\w\d])'
                if re.search(pattern, stripped):
                    # Skip if it's in a comment
                    code_part = stripped.split("#")[0]
                    if re.search(pattern, code_part):
                        violations.append(Violation(
                            f, i, "P1: Magic Numbers",
                            f"Found magic number {magic} — should be {const_name}",
                            f"Import from config.py: `from config import {const_name}`. {desc}."
                        ))

    return violations


def check_duplicated_softmin(files):
    """Principle #2: Soft-min weighting should be a shared utility."""
    violations = []
    softmin_files = []

    for f in files:
        try:
            content = f.read_text()
        except Exception:
            continue
        if "softmax" in content and "temperature" in content and "weighted" in content.lower():
            # Likely a soft-min weighting pattern
            lines = content.split("\n")
            for i, line in enumerate(lines, 1):
                if "softmax" in line and "temperature" in line:
                    softmin_files.append((f, i))

    if len(softmin_files) > 1:
        for f, line in softmin_files:
            violations.append(Violation(
                f, line, "P2: Duplicated Logic",
                "Soft-min weighting pattern duplicated across files",
                "Extract to a shared `soft_min_safety()` function in safety/dynamics.py and import it."
            ))

    return violations


def check_missing_shape_assertions(files):
    """Principle #3: Functions accepting tensors should assert shapes at boundaries."""
    violations = []
    # Check key boundary functions
    boundary_functions = {
        "forward_rollout": "safety/dynamics.py",
        "evaluate_safety_along_trajectory": "safety/dynamics.py",
    }

    for f in files:
        try:
            content = f.read_text()
        except Exception:
            continue

        for func_name, expected_file in boundary_functions.items():
            if f"def {func_name}" in content:
                # Check if there's an assert within the next 10 lines
                lines = content.split("\n")
                for i, line in enumerate(lines):
                    if f"def {func_name}" in line:
                        # Look ahead 25 lines for an assert (docstrings push them further)
                        lookahead = "\n".join(lines[i:i+25])
                        if "assert" not in lookahead and ".shape" not in lookahead:
                            violations.append(Violation(
                                f, i + 1, "P3: Boundary Validation",
                                f"`{func_name}()` has no shape assertions on tensor inputs",
                                f"Add `assert state.dim() == 2 and state.shape[-1] == 3` (and similar for other params) at the top of the function."
                            ))

    return violations


def check_checkpoint_loading(files):
    """Principle #4: Consistent checkpoint loading."""
    violations = []

    for f in files:
        try:
            content = f.read_text()
            lines = content.split("\n")
        except Exception:
            continue

        for i, line in enumerate(lines, 1):
            if "noqa" in line:
                continue
            if "torch.load" in line and "weights_only=False" in line:
                violations.append(Violation(
                    f, i, "P4: Checkpoint Loading",
                    "Using weights_only=False — inconsistent and insecure",
                    "Use weights_only=True for state_dict loading. If the checkpoint contains non-tensor data, restructure to save/load separately."
                ))

    return violations


def check_naming(files):
    """Principle #6: Consistent naming conventions."""
    violations = []

    # Check for ambiguous 'model' when it could be policy or value_fn
    for f in files:
        if f.name in ("siren.py", "config.py", "__init__.py"):
            continue
        try:
            content = f.read_text()
            lines = content.split("\n")
        except Exception:
            continue

        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue

            # Check for bare 'threshold' that should be 'safety_margin'
            if "threshold" in stripped and "safety" in content.lower() and "margin" not in stripped:
                if "is_safe" in stripped or "def " in stripped:
                    violations.append(Violation(
                        f, i, "P6: Naming",
                        "'threshold' should be 'safety_margin' for V-based safety checks",
                        "Rename parameter to 'safety_margin' for consistency across the codebase."
                    ))

    return violations


def check_unused_imports(files):
    """Check for unused imports (dead code signal)."""
    violations = []

    for f in files:
        try:
            content = f.read_text()
            tree = ast.parse(content)
        except Exception:
            continue

        imports = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[-1]
                    imports[name] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    name = alias.asname or alias.name
                    imports[name] = node.lineno

        # Simple check: see if the imported name appears elsewhere in the file
        lines = content.split("\n")
        for name, lineno in imports.items():
            if name == "*":
                continue
            # Count occurrences (excluding the import line itself)
            count = 0
            for i, line in enumerate(lines, 1):
                if i == lineno:
                    continue
                if name in line:
                    count += 1
            if count == 0:
                # Skip if the import line has a noqa comment
                import_line = lines[lineno - 1] if lineno <= len(lines) else ""
                if "noqa" in import_line:
                    continue
                violations.append(Violation(
                    f, lineno, "Dead Code",
                    f"Import '{name}' appears unused",
                    f"Remove unused import, or add a `# noqa: re-export` comment if it's re-exported."
                ))

    return violations


def run_all_checks(files):
    violations = []
    violations.extend(check_magic_numbers(files))
    violations.extend(check_duplicated_softmin(files))
    violations.extend(check_missing_shape_assertions(files))
    violations.extend(check_checkpoint_loading(files))
    violations.extend(check_naming(files))
    violations.extend(check_unused_imports(files))
    return violations


def main():
    parser = argparse.ArgumentParser(description="Golden Principles Linter")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on violations")
    args = parser.parse_args()

    print(f"Scanning {len(PYTHON_FILES)} Python files...\n")

    violations = run_all_checks(PYTHON_FILES)

    if not violations:
        print("All golden principles satisfied. No violations found.")
        return 0

    # Group by principle
    by_principle = defaultdict(list)
    for v in violations:
        by_principle[v.principle].append(v)

    total = len(violations)
    print(f"Found {total} violation(s) across {len(by_principle)} principle(s):\n")

    for principle, vs in sorted(by_principle.items()):
        print(f"### {principle} ({len(vs)} violations)")
        for v in vs:
            print(v)
        print()

    print(f"Total: {total} violations")
    print("Run with --strict to fail CI on violations.")
    print("See docs/design-docs/golden-principles.md for rules, docs/exec-plans/tech-debt-tracker.md for fix status.")

    if args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
