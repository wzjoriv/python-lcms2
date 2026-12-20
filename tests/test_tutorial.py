"""
Every lesson script in ``tutorial/`` runs cleanly, prints something and draws its figures headless.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import runpy
import shutil
import sys
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "_ext"))

import tutorial_pages  # noqa: E402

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
    lessons = {path.parent for path in (ROOT / "tutorial").glob("*/*/README.md")}
    assert len(SCRIPTS) >= 8
    assert len(SCRIPTS) == len(lessons)


@pytest.mark.filterwarnings("ignore:.*non-interactive.*:UserWarning")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.parent.name)
def test_example_runs(script, tmp_path):
    if (script.parent / "assets").is_dir():
        shutil.copytree(script.parent / "assets", tmp_path / "assets")
    assert _run(script, tmp_path).strip()


def test_notebooks_and_readmes_sit_next_to_scripts():
    missing = [
        path.name
        for path in SCRIPTS
        if not (path.with_suffix(".ipynb").exists() and (path.parent / "README.md").exists())
    ]
    assert not missing


def test_tutorial_pages_render():
    folders = (
        {path.parent for path in SCRIPTS} | {path.parent.parent for path in SCRIPTS} | {ROOT / "tutorial"}
    )
    for folder in folders:
        text = tutorial_pages.page(folder)
        assert "<img" not in text, folder
        assert not re.findall(r"\]\([^)\s]*(?:/|README\.md)\)", text), folder


def test_lesson_page_has_title_files_and_next():
    folder = ROOT / "tutorial" / "01_basics" / "01_conversions"
    lines = tutorial_pages.page(folder).splitlines()
    assert lines[0].startswith("# 1.1 ")
    assert any(line.startswith("**Files:** [`conversions.py`](https://github.com/") for line in lines)
    assert "](../02_profiles/index.md)" in "\n".join(lines)


def test_chapters_have_toctrees_and_overview_does_not():
    overview = tutorial_pages.page(ROOT / "tutorial")
    assert overview.startswith("# Course overview\n")
    assert "{toctree}" not in overview
    assert "01_conversions/index" in tutorial_pages.page(ROOT / "tutorial" / "01_basics")


def test_tutorial_pages_are_stable(tmp_path):
    first = {path: path.read_bytes() for path in tutorial_pages.generate(tmp_path)}
    stamps = {path: path.stat().st_mtime_ns for path in first}
    second = tutorial_pages.generate(tmp_path)
    assert set(second) == set(first)
    assert all(
        path.read_bytes() == first[path] and path.stat().st_mtime_ns == stamps[path] for path in second
    )


def test_next_links_follow_lesson_order():
    for script, following in zip(SCRIPTS[:-1], SCRIPTS[1:], strict=True):
        found = re.findall(r"Next: \[[^\]]*\]\(([^)]+)\)", script.read_text(encoding="utf-8"))
        assert [(script.parent / link).resolve() for link in found] == [following.resolve()], script


def test_course_table_lists_every_chapter():
    table = (ROOT / "docs" / "start" / "tutorial.rst").read_text(encoding="utf-8")
    listed = re.findall(r":doc:`\.\./tutorial/(\d\d_[a-z_]+)/index`", table)
    chapters = sorted(path.name for path in (ROOT / "tutorial").glob("[0-9][0-9]_*") if path.is_dir())
    assert listed == chapters


def test_readme_images_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paths = re.findall(
        r"raw\.githubusercontent\.com/wzjoriv/python-lcms2/main/([^)\s]+\.(?:png|jpg))", readme
    )
    assert paths
    assert [path for path in paths if not (ROOT / path).is_file()] == []
