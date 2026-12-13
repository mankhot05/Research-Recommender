"""Static checks on the Docker setup (no Docker needed to run them)."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _dockerfile_lines() -> list[str]:
    """Dockerfile instructions, without comments or blank lines."""
    lines = (ROOT / "Dockerfile").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def _dockerignore() -> set[str]:
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def test_dockerignore_keeps_secrets_and_local_env_out_of_the_build():
    assert {".env", ".env.*", ".venv/", ".git/"} <= _dockerignore()


def test_dockerfile_bakes_in_no_secrets():
    for line in _dockerfile_lines():
        if line.startswith("COPY"):
            assert ".env" not in line, line
        if line.startswith(("ENV", "ARG")):
            secret = re.search(r"KEY|TOKEN|SECRET|PASSWORD", line, re.IGNORECASE)
            assert not secret, line


def test_dockerfile_runs_as_non_root_user():
    users = [line.split()[1] for line in _dockerfile_lines() if line.startswith("USER")]

    assert users, "no USER instruction"
    assert users[-1] not in {"root", "0"}


def test_dockerfile_installs_core_requirements_and_the_scientific_extra():
    dockerfile = (ROOT / "Dockerfile").read_text()
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]

    assert "pip install --no-cache-dir -r requirements.txt" in dockerfile
    # The scientific build reads this extra by name, so renaming it breaks the image.
    assert "['optional-dependencies']['scientific']" in dockerfile
    assert "scientific" in extras
    assert "https://download.pytorch.org/whl/cpu" in dockerfile


def test_dockerfile_uses_exec_form_cmd():
    # The last CMD is the one Docker runs (HEALTHCHECK's CMD comes earlier).
    cmd = [line for line in _dockerfile_lines() if line.startswith("CMD")][-1]

    assert cmd.startswith('CMD ["uvicorn", "app.main:app"')
