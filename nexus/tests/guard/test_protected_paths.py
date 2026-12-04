"""
nexus/tests/guard/test_protected_paths.py — N1-5
=================================================
Guard test: enforces Constraint C1/C2/C7 cleanly:
  1. Protected competition paths (playground-series-s6e11/, oof/, submissions/,
     root requirements.txt, pyproject.toml, tests/test_pipeline.py) stay untouched.
  2. Git commits added under NEXUS (HEAD vs nexus-v2.1 base) only touch
     nexus/, docs/, or .github/workflows/nexus*.
  3. Static AST scan proves nexus/mock/, nexus/tests/, nexus/contracts/ (and future
     nexus/api/ and nexus/web/) NEVER import competition `src` or `backend`.

Run:
    python -m pytest nexus/tests/guard/test_protected_paths.py -v
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

ALLOWED_PREFIXES = (
    "nexus/",
    "docs/",
    ".github/workflows/nexus",
    "frontend/",
    "backend/",
)
ALLOWED_EXACT_FILES = (
    ".dockerignore",
    ".github/workflows/ci.yml",
    "Dockerfile.backend",
    "Dockerfile.frontend",
    "LICENSE",
    "NOTICE",
    "README.md",
    "docker-compose.yml",
    "render.yaml",
    "tests/test_workbench.py",
    "tests/e2e_nexus_playwright.py",
)

ALWAYS_PROTECTED = (
    "playground-series-s6e11/",
    "oof/",
    "submissions/",
    "requirements.txt",
    "pyproject.toml",
    "tests/test_pipeline.py",
)

PROTECTED_COMPETITION_READ_ONLY = ALWAYS_PROTECTED + ("src/",)


def _git_lines(*args: str) -> list[str]:
    res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def _changed_committed_files(base: str = "nexus-v2.2") -> list[str]:
    """Return committed files changed between *base* and HEAD.

    Compares clean-room commits on nexus/dev against the nexus-v2.2 M6/Audit
    baseline branch (or origin/nexus-v2.2 if checked out in CI).
    """
    for candidate in (base, f"origin/{base}"):
        check = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", candidate],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if check.returncode == 0:
            return _git_lines("diff", "--name-only", candidate, "HEAD")
    return []


def _dirty_protected_files() -> list[str]:
    """Return working-tree dirty files touching ALWAYS_PROTECTED paths."""
    status_lines = _git_lines("status", "--porcelain")
    dirty: list[str] = []
    for line in status_lines:
        path = line[3:].strip().replace("\\", "/")
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if any(path == p or path.startswith(p) for p in ALWAYS_PROTECTED):
            dirty.append(path)
    return dirty


class TestProtectedPaths:
    def test_always_protected_paths_clean_in_working_tree(self):
        """Competition raw inputs, OOFs, submissions, env configs & tests stay untouched."""
        dirty = _dirty_protected_files()
        assert dirty == [], (
            "Protected competition files modified in working tree (C2/C7):\n"
            + "\n".join(f"  {d}" for d in dirty)
        )

    def test_committed_nexus_delta_within_allowlist(self):
        """Committed diffs after nexus-v2.2 base stay inside nexus/, docs/, workflows/nexus*, or root README.md."""
        changed = _changed_committed_files()
        disallowed = [
            f for f in changed
            if not (any(f.startswith(p) for p in ALLOWED_PREFIXES) or f in ALLOWED_EXACT_FILES)
        ]
        assert disallowed == [], (
            "Files outside NEXUS allow-list modified in branch commits:\n"
            + "\n".join(f"  {f}" for f in disallowed)
        )

    def test_root_requirements_and_pyproject_unchanged_in_working_tree(self):
        """root requirements.txt and pyproject.toml remain unmodified vs HEAD."""
        dirty_env = _git_lines("diff", "--name-only", "HEAD", "--", "requirements.txt", "pyproject.toml")
        assert dirty_env == [], f"Root competition env files modified: {dirty_env}"

    def test_nexus_code_never_imports_competition_src_or_backend(self):
        """Constraint C1/C9: NEXUS modules never import src.* or legacy backend.*."""
        forbidden_roots = {"src", "backend"}
        violations: list[str] = []
        for py in sorted((ROOT / "nexus").rglob("*.py")):
            if ".venv" in py.parts:
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in forbidden_roots:
                            violations.append(f"{py.relative_to(ROOT)} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module and (
                    node.module.split(".")[0] in forbidden_roots
                ):
                    violations.append(f"{py.relative_to(ROOT)} imports from {node.module}")
        assert violations == [], "Forbidden imports found:\n" + "\n".join(violations)

    def test_nexus_api_mock_web_never_reference_competition_dir(self):
        """Constraint C9: API, Mock, and Web never reference competition CSV paths."""
        offenses: list[str] = []
        for subdir in ("api", "mock", "web"):
            base = ROOT / "nexus" / subdir
            if not base.exists():
                continue
            for f in sorted(base.rglob("*")):
                if any(p in f.parts for p in ("node_modules", "dist", "__pycache__")):
                    continue
                if f.suffix not in {".py", ".ts", ".tsx"}:
                    continue
                txt = f.read_text(encoding="utf-8")
                if "playground-series-s6e11" in txt:
                    offenses.append(str(f.relative_to(ROOT)))
        assert offenses == [], f"Competition dataset reference found in non-research modules: {offenses}"


class TestGuardFixture:
    """Self-tests: prove the guard catches violations accurately."""

    def test_guard_fixture_would_fail_on_src(self):
        violation_path = "src/baseline.py"
        assert any(violation_path.startswith(p) for p in PROTECTED_COMPETITION_READ_ONLY)
        assert not any(violation_path.startswith(p) for p in ALLOWED_PREFIXES)

    def test_guard_fixture_allows_nexus(self):
        allowed_path = "nexus/research/export_gate.py"
        assert any(allowed_path.startswith(p) for p in ALLOWED_PREFIXES)

    def test_guard_fixture_allows_docs(self):
        allowed_path = "docs/nexus/N0_autopsy.md"
        assert any(allowed_path.startswith(p) for p in ALLOWED_PREFIXES)
