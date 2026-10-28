"""Repository packaging checks: Makefile interpreter choice, extras, Dockerfile and metadata."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAKE = shutil.which("make")


def _fake_python(path: Path, ok: bool) -> None:
    """A stand-in interpreter whose ``-c <version check>`` succeeds (>= 3.10) or fails (too old)."""
    path.write_text(f"#!/bin/sh\nexit {0 if ok else 1}\n")
    path.chmod(0o755)


def _make(tmp_path: Path, *args: str, dry_run: bool) -> subprocess.CompletedProcess[str]:
    """Run make with a PATH that holds only the fake interpreters (``make`` itself by full path)."""
    assert MAKE is not None
    cmd = [MAKE, "-f", str(ROOT / "Makefile"), f"VENV={tmp_path / 'venv'}", *args]
    if dry_run:
        cmd.insert(1, "-n")
    env = {"PATH": str(tmp_path / "bin"), "SHELL": "/bin/sh"}
    return subprocess.run(
        cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )


@pytest.mark.skipif(MAKE is None or sys.platform == "win32", reason="needs GNU make and a POSIX sh")
def test_makefile_skips_python_older_than_3_10(tmp_path: Path) -> None:
    """A stock macOS ``python3`` is 3.9: make must prefer a newer interpreter that is on PATH."""
    (tmp_path / "bin").mkdir()
    _fake_python(tmp_path / "bin" / "python3", ok=False)  # 3.9
    _fake_python(tmp_path / "bin" / "python3.11", ok=True)
    _fake_python(tmp_path / "bin" / "python3.10", ok=True)
    proc = _make(tmp_path, "install", dry_run=True)
    assert proc.returncode == 0, proc.stderr
    assert "python3.11 -m venv" in proc.stdout  # 3.11 is tried before 3.10, python3 is skipped


@pytest.mark.skipif(MAKE is None or sys.platform == "win32", reason="needs GNU make and a POSIX sh")
def test_makefile_fails_clearly_without_python_3_10(tmp_path: Path) -> None:
    (tmp_path / "bin").mkdir()
    _fake_python(tmp_path / "bin" / "python3", ok=False)
    proc = _make(tmp_path, "install", dry_run=False)
    assert proc.returncode != 0
    assert "needs Python >= 3.10" in proc.stderr
    assert not (tmp_path / "venv").exists()


@pytest.mark.skipif(MAKE is None or sys.platform == "win32", reason="needs GNU make and a POSIX sh")
def test_makefile_python_override_wins(tmp_path: Path) -> None:
    (tmp_path / "bin").mkdir()
    proc = _make(tmp_path, "install", "PYTHON=/opt/py/bin/python3.13", dry_run=True)
    assert proc.returncode == 0, proc.stderr
    assert "/opt/py/bin/python3.13 -m venv" in proc.stdout


def test_laz_extra_is_declared_and_installed_in_the_image() -> None:
    """.laz uploads need a LAZ backend: an installable extra, and the Docker image must use it."""
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert re.search(r'^laz\s*=\s*\["laspy\[lazrs\]', pyproject, flags=re.MULTILINE)
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert re.search(r'^RUN pip install "\.\[laz\]"', dockerfile, flags=re.MULTILINE)


def test_dockerfile_does_not_ship_an_unserved_viewer() -> None:
    """The API serves no static files, so copying viewer/ into the image would only be dead weight."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert not re.search(r"^COPY\s+viewer/", dockerfile, flags=re.MULTILINE)
    api = (ROOT / "src" / "trenchtwin" / "api.py").read_text()
    assert "StaticFiles" not in api


def test_package_description_does_not_overclaim() -> None:
    """House connections are not modelled (README limitations, ROADMAP)."""
    pyproject = (ROOT / "pyproject.toml").read_text()
    description = re.search(r'^description\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
    assert description is not None
    assert "house connection" not in description.group(1).lower()


# ---------------------------------------------------------------------------------------------
# README / docs consistency
# ---------------------------------------------------------------------------------------------
READMES = ("README.md", "README.de.md")


@pytest.mark.parametrize("name", READMES)
def test_readme_relative_links_resolve(name: str) -> None:
    text = (ROOT / name).read_text()
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
    local = [t for t in targets if not re.match(r"[a-z]+:", t) and not t.startswith("mailto")]
    assert local, "no relative links found"
    missing = [t for t in local if not (ROOT / t).exists()]
    assert not missing, f"{name} links to missing files: {missing}"


@pytest.mark.parametrize("name", READMES)
def test_readme_links_evidence_docs_and_documents_georeferencing_options(name: str) -> None:
    """The READMEs must point to the robustness and georeferencing docs and name every CLI option."""
    text = (ROOT / name).read_text()
    for doc in ("docs/ROBUSTNESS.md", "docs/GEOREFERENCING.md", "docs/BENCHMARK.md"):
        assert doc in text, f"{name} does not link {doc}"
    from typer.testing import CliRunner

    from trenchtwin.cli import app

    # rich may wrap or colour the help text, so compare option names after removing control codes
    help_text = CliRunner().invoke(app, ["process", "--help"], terminal_width=200).output
    options = set(re.findall(r"--(origin-x|origin-y|rotation-deg|crs)\b", help_text))
    assert options == {"origin-x", "origin-y", "rotation-deg", "crs"}
    for option in options:
        assert f"--{option}" in text, f"{name} does not mention --{option}"


def test_readme_no_longer_claims_there_is_no_rotation() -> None:
    """Rotation and translation are implemented for DXF and GeoJSON (docs/GEOREFERENCING.md)."""
    english = (ROOT / "README.md").read_text()
    german = (ROOT / "README.de.md").read_text()
    assert "no rotation or reprojection" not in english
    assert "weder Drehung noch" not in german
    assert "Known failure modes" in english
    assert "Bekannte Fehlerfälle" in german
    # a green QA verdict must not be presented as proof that every pipe was found
    assert "does not certify" in english
    assert "belegt nicht" in german
