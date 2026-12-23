from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_vector_core_dependency_is_pinned_to_v1_14_0() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]

    vector_specs = [dep for dep in dependencies if dep.startswith("vector-core @ git+")]

    assert vector_specs == [
        "vector-core @ git+https://github.com/michaelkrauty/vector-core.git@v1.14.0"
    ]

    uv_sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    assert uv_sources.get("vector-core", {}).get("tag") == "v1.14.0"


def test_readme_install_example_uses_current_vector_core_pin() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "vector-core.git@v1.14.0" in readme
    assert "mcp-docs.git@v1.0.0" not in readme


def test_project_version_is_v1_9_1() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["version"] == "1.9.1"


def test_runtime_version_matches_project_metadata() -> None:
    import mcp_docs

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert mcp_docs.__version__ == pyproject["project"]["version"]


def test_runtime_dependency_bounds() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    assert "markitdown[all]>=0.1.5,<0.2" in dependencies
    assert "httpx>=0.27.0,<1" in dependencies
