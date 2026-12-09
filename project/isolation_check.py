"""Static analysis — forbids network/OS imports in agent code (isolation check)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Iterable

FORBIDDEN_ROOTS = {"os", "sys", "subprocess", "socket", "requests", "urllib", "shutil", "ctypes"}

CHECK_FILES = ["agents.py", "dqn_agent.py", "environment.py"]


def _module_name(node) -> str | None:
    """Return the top-level module name from an ``import`` or ``from X import Y`` node."""
    if isinstance(node, ast.Import):
        # Each alias may have its own dotted name; report any forbidden root.
        return node.names[0].name.split(".")[0] if node.names else None
    if isinstance(node, ast.ImportFrom):
        return node.module.split(".")[0] if node.module else None
    return None


def _check_file(path: Path) -> tuple[bool, list[str]]:
    violations: list[str] = []
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            root = _module_name(node)
            if root in FORBIDDEN_ROOTS:
                line = node.lineno
                violations.append(f"line {line}: forbidden import of '{root}'")

    return len(violations) == 0, violations


def main() -> None:
    project_root = Path(__file__).resolve().parent
    all_pass = True

    for rel in CHECK_FILES:
        file_path = project_root / rel
        if not file_path.exists():
            print(f"[SKIP] {rel} — file not found")
            continue

        ok, violations = _check_file(file_path)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {rel}")
        for v in violations:
            print(f"       {v}")
        if not ok:
            all_pass = False

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
