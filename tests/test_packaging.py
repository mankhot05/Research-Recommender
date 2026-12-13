"""Checks the dependency split: a small core install, and PyTorch only as an extra."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _name(requirement: str) -> str:
    """The normalized package name of a requirement like 'pinecone>=10'."""
    name = re.split(r"[\s\[<>=!~;]", requirement.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirements_txt() -> set[str]:
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    return {_name(line) for line in lines if line.strip() and not line.startswith("#")}


def _pyproject() -> tuple[set[str], dict[str, set[str]]]:
    """The core runtime dependencies, and each optional extra's dependencies."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    runtime = {_name(r) for r in project["dependencies"]}
    extras = {
        extra: {_name(r) for r in reqs}
        for extra, reqs in project["optional-dependencies"].items()
    }
    return runtime, extras


def test_requirements_txt_lists_exactly_the_core_runtime_dependencies():
    runtime, _ = _pyproject()

    assert _requirements_txt() == runtime


def test_core_install_has_no_pytorch():
    runtime, extras = _pyproject()

    assert {"sentence-transformers", "torch"} & runtime == set()
    assert "sentence-transformers" in extras["scientific"]
    assert {"pytest", "ruff"} <= extras["dev"]


def test_importing_api_with_openai_embedder_does_not_import_torch():
    # A fresh interpreter, because this test process may already have loaded torch.
    code = (
        "import sys, app.main\n"
        "names = ('torch', 'sentence_transformers')\n"
        "loaded = [n for n in names if sys.modules.get(n) is not None]\n"
        "assert not loaded, f'imported {loaded}'\n"
    )
    env = {**os.environ, "EMBEDDER": "openai"}

    # check=False: we assert on the return code ourselves to show stderr on failure.
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
