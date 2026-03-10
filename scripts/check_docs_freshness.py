"""
Doc Freshness Checker

Scans all markdown files for broken cross-references and staleness signals.
Run periodically to catch docs that have drifted from reality.

Usage:
    python scripts/check_docs_freshness.py           # Report only
    python scripts/check_docs_freshness.py --strict   # Exit 1 on issues
"""

import argparse
import re
import sys
from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parent.parent
MD_FILES = sorted(ROOT.glob("**/*.md"))
MD_FILES = [f for f in MD_FILES if ".git" not in str(f)]
PY_FILES = sorted(ROOT.glob("**/*.py"))
PY_FILES = [f for f in PY_FILES if "__pycache__" not in str(f)]

ALL_FILES = set()
for f in ROOT.rglob("*"):
    if f.is_file() and ".git" not in str(f) and "__pycache__" not in str(f):
        ALL_FILES.add(str(f.relative_to(ROOT)))


def check_broken_references():
    """Find markdown files that reference paths that don't exist."""
    issues = []

    # Pattern: backtick-wrapped paths that look like file references
    path_pattern = re.compile(r'`([a-zA-Z][\w\-./]*\.\w+)`')
    # Pattern: bare paths in tables or prose
    bare_path_pattern = re.compile(r'(?:docs/|scripts/|models/|safety/|envs/|planning/)[\w\-./]+\.\w+')

    for md in MD_FILES:
        try:
            content = md.read_text()
        except Exception:
            continue

        rel_md = md.relative_to(ROOT)
        references = set()

        for match in path_pattern.finditer(content):
            ref = match.group(1)
            # Skip things that are clearly code, not file paths
            if " " in ref or "(" in ref or "=" in ref:
                continue
            # Skip config.X references and library references (torch.X, np.X, etc.)
            if ref.startswith(("config.", "torch.", "np.", "self.", "http")):
                continue
            # Only check paths that have a directory separator — bare filenames
            # like `dynamics.py` are too ambiguous (could be prose references)
            if "/" not in ref:
                continue
            references.add(ref)

        for match in bare_path_pattern.finditer(content):
            references.add(match.group(0))

        for ref in references:
            # Check if the referenced file exists
            if ref not in ALL_FILES:
                # Maybe it's a directory reference
                ref_path = ROOT / ref
                if not ref_path.exists():
                    issues.append(
                        f"  {rel_md}: references `{ref}` — file not found"
                    )

    return issues


def check_staleness():
    """Flag docs that mention dates and may be stale."""
    issues = []
    today = datetime.now()

    for md in MD_FILES:
        try:
            content = md.read_text()
        except Exception:
            continue

        rel_md = md.relative_to(ROOT)

        # Check for "Last scan:" or "Last updated:" with dates
        date_pattern = re.compile(r'(?:Last (?:scan|updated?)|Date):?\s*(\d{4}-\d{2}-\d{2})')
        for match in date_pattern.finditer(content):
            try:
                doc_date = datetime.strptime(match.group(1), "%Y-%m-%d")
                age = (today - doc_date).days
                if age > 30:
                    issues.append(
                        f"  {rel_md}: last updated {match.group(1)} ({age} days ago) — may be stale"
                    )
            except ValueError:
                pass

        # Check for empty "Results" or "Pending" sections
        if "*Pending results.*" in content or "*Awaiting" in content:
            issues.append(
                f"  {rel_md}: has pending/awaiting sections — needs results filled in"
            )

    return issues


def check_claude_md_accuracy():
    """Verify CLAUDE.md repo map matches actual files."""
    issues = []
    claude_md = ROOT / "CLAUDE.md"
    if not claude_md.exists():
        issues.append("  CLAUDE.md does not exist!")
        return issues

    content = claude_md.read_text()

    # Extract file references from the repo map section
    in_map = False
    for line in content.split("\n"):
        if line.strip() == "```" and in_map:
            break
        if in_map:
            # Lines like "  dynamics.py    Differentiable..."
            stripped = line.strip()
            if stripped and not stripped.endswith("/") and "." in stripped.split()[0]:
                filename = stripped.split()[0]
                # This is a relative name within its directory — skip checking
                # (would need directory context to resolve)
                pass
        if "Repository Map" in line:
            in_map = True

    # Check that docs/ references in the Deeper Context table are valid
    table_pattern = re.compile(r'\| `([^`]+)` \|')
    for match in table_pattern.finditer(content):
        ref = match.group(1)
        if not (ROOT / ref).exists():
            issues.append(
                f"  CLAUDE.md: Deeper Context table references `{ref}` — file not found"
            )

    return issues


def main():
    parser = argparse.ArgumentParser(description="Doc Freshness Checker")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on issues")
    args = parser.parse_args()

    print(f"Scanning {len(MD_FILES)} markdown files...\n")

    all_issues = []

    print("### Broken References")
    broken = check_broken_references()
    if broken:
        for issue in broken:
            print(issue)
        all_issues.extend(broken)
    else:
        print("  None found.")

    print("\n### Staleness Signals")
    stale = check_staleness()
    if stale:
        for issue in stale:
            print(issue)
        all_issues.extend(stale)
    else:
        print("  None found.")

    print("\n### CLAUDE.md Accuracy")
    accuracy = check_claude_md_accuracy()
    if accuracy:
        for issue in accuracy:
            print(issue)
        all_issues.extend(accuracy)
    else:
        print("  None found.")

    print(f"\nTotal: {len(all_issues)} issue(s)")

    if all_issues and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
