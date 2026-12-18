"""
Every lesson script in ``tutorial/`` runs cleanly, prints something and draws its figures headless.
"""

from __future__ import annotations

import contextlib
import io
import os
import runpy
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "tutorial").glob("[0-9][0-9]_*/[0-9][0-9]_*/*.py"))


def _run(script: Path, cwd: Path) -> str:
    out = io.StringIO()
    previous = Path.cwd()
    os.chdir(cwd)
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(script), run_name="__main__")
    finally:
        os.chdir(previous)
        plt.close("all")
    return out.getvalue()


def test_tutorial_scripts_exist():
    assert len(SCRIPTS) >= 8


@pytest.mark.filterwarnings("ignore:.*non-interactive.*:UserWarning")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.parent.name)
def test_example_runs(script, tmp_path, monkeypatch):
    monkeypatch.setenv("LCMS2_EXAMPLES_OUT", str(tmp_path))
    assert _run(script, tmp_path).strip()


def test_notebooks_and_readmes_sit_next_to_scripts():
    missing = [
        path.name
        for path in SCRIPTS
        if not (path.with_suffix(".ipynb").exists() and (path.parent / "README.md").exists())
    ]
    assert not missing


def test_tutorial_pages_render():
    import sys

    sys.path.insert(0, str(ROOT / "docs" / "_ext"))
    import tutorial_pages

    folders = (
        {path.parent for path in SCRIPTS} | {path.parent.parent for path in SCRIPTS} | {ROOT / "tutorial"}
    )
    for folder in folders:
        prose = [line for line in tutorial_pages.page(folder).splitlines() if not line.startswith(" ")]
        assert not [line for line in prose if "](" in line or "<img" in line], folder
