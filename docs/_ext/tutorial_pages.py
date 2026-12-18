"""
Sphinx extension: the ``tutorial/`` folder as the site's Tutorial section.

The tutorial READMEs stay the source of truth. When the build starts, each one becomes an ``index.rst`` under
``docs/tutorial/`` (git-ignored) with its pictures. Links between lessons and chapters become page links, links
to other files point at the repository, and a lesson page links its script and notebook. A file is rewritten only
when its content changes, so unchanged lessons are not read again. Link text must be plain: rst cannot nest code
in a link, and a link whose target is missing is reported as a warning.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

try:
    from sphinx.util import logging
except ImportError:
    import logging

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tutorial"
TARGET = "tutorial"
REPO = "https://github.com/wzjoriv/python-lcms2"
BRANCH = "main"
OVERVIEW_TITLE = "Tutorial"
PICTURE = re.compile(r'<p align="center">\s*<img src="([^"]+)" alt="([^"]*)"(?: width="(\d+)")?\s*/?>\s*</p>')
LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)\s]+)\)")
CODE = re.compile(r"(?<!`)`([^`]+)`(?!`)")
FENCE = re.compile(r"^```(\w*)\s*$")
HEADING = re.compile(r"^(#+) (.+)$")
NUMBER = re.compile(r"^(\d+)_")
UNDERLINE = {1: "=", 2: "-", 3: "~"}
LOGGER = logging.getLogger(__name__)
SKIP = {"__pycache__", ".ipynb_checkpoints", "outputs"}


def _github(path: Path) -> str:
    """The repository URL of *path*: a folder's tree or a file's blob."""
    kind = "tree" if path.is_dir() else "blob"
    return f"{REPO}/{kind}/{BRANCH}/{path.relative_to(ROOT).as_posix()}"


def _link(match: re.Match[str], folder: Path) -> str:
    text, target = match[1], match[2]
    if re.match(r"^[a-z]+:", target):
        return f"`{text} <{target}>`__"
    path = (folder / target.partition("#")[0]).resolve()
    if path.is_dir() and (path / "README.md").exists() and path.is_relative_to(SOURCE):
        page = Path(os.path.relpath(path, folder)) / "index"
        return f":doc:`{text} <{page.as_posix()}>`"
    if path.exists():
        return f"`{text} <{_github(path)}>`__"
    LOGGER.warning("tutorial link to a missing file: %s in %s", target, folder / "README.md")
    return text


def _inline(line: str, folder: Path) -> str:
    """Markdown inline code and links as reStructuredText."""
    parts = re.split(r"(`[^`]+`)", line)
    out = []
    for part in parts:
        if CODE.fullmatch(part):
            out.append(f"`{part}`")
        else:
            out.append(LINK.sub(lambda match: _link(match, folder), part))
    return "".join(out)


def _number(folder: Path) -> str:
    """``"1.2"`` for ``01_basics/02_profiles``, ``"1"`` for ``01_basics``."""
    parts = [NUMBER.match(part) for part in folder.relative_to(SOURCE).parts]
    return ".".join(str(int(found[1])) for found in parts if found)


def _files(folder: Path) -> list[str]:
    """Links to a lesson's script and notebook in the repository."""
    files = sorted((path for path in folder.iterdir() if path.suffix in (".py", ".ipynb")), key=lambda path: path.suffix != ".py")
    links = " · ".join(f"`{path.name} <{_github(path)}>`__" for path in files)
    return [f"**Files:** {links} · `the lesson folder <{_github(folder)}>`__", ""] if files else []


def _picture(match: re.Match[str]) -> list[str]:
    src, alt, width = match[1], match[2], match[3]
    lines = [f".. image:: {src}", f"   :alt: {alt}", "   :align: center"]
    if width:
        lines.insert(2, f"   :width: {width}px")
    return [*lines, ""]


def _title(text: str, folder: Path) -> str:
    if folder == SOURCE:
        return OVERVIEW_TITLE
    if folder.parent == SOURCE:
        return text
    return f"{_number(folder)} {text}"


def page(folder: Path) -> str:
    """The reStructuredText page of the README in *folder*."""
    lines = (folder / "README.md").read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    fence: str | None = None
    titled = False
    for line in lines:
        opened = FENCE.match(line)
        if fence is not None:
            if line.startswith("```"):
                fence = None
                out.append("")
            else:
                out.append(f"   {line}" if line.strip() else "")
            continue
        if opened:
            fence = opened[1] or "text"
            out += [f".. code-block:: {fence}", ""]
            continue
        heading = HEADING.match(line)
        if heading:
            level = len(heading[1])
            text = _inline(heading[2], folder)
            if level == 1 and not titled:
                text = _title(heading[2], folder)
                titled = True
            out += [text, UNDERLINE.get(level, "~") * len(text), ""]
            if level == 1 and folder.parent != SOURCE and folder != SOURCE:
                out += _files(folder)
            continue
        picture = PICTURE.fullmatch(line.strip())
        if picture:
            out += _picture(picture)
            continue
        out.append(_inline(line, folder))
    children = sorted(path for path in folder.iterdir() if path.is_dir() and (path / "README.md").exists())
    if children:
        entries = [f"   {child.name}/index" for child in children]
        out += ["", ".. toctree::", "   :hidden:", "   :maxdepth: 1", "", *entries]
    return "\n".join(out).rstrip() + "\n"


def _write(path: Path, data: bytes) -> None:
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def generate(out: Path) -> list[Path]:
    """Write the tutorial pages and their pictures under *out*; remove pages whose lesson is gone."""
    written: list[Path] = []
    for readme in sorted(SOURCE.rglob("README.md")):
        folder = readme.parent
        if SKIP & set(folder.relative_to(SOURCE).parts):
            continue
        target = out / folder.relative_to(SOURCE)
        _write(target / "index.rst", page(folder).encode("utf-8"))
        written.append(target / "index.rst")
        pictures = folder / "outputs"
        if pictures.is_dir():
            for picture in pictures.iterdir():
                if picture.is_file():
                    _write(target / "outputs" / picture.name, picture.read_bytes())
                    written.append(target / "outputs" / picture.name)
    keep = set(written)
    for stale in [path for path in out.rglob("*") if path.is_file() and path not in keep]:
        stale.unlink()
    for empty in sorted((path for path in out.rglob("*") if path.is_dir()), reverse=True):
        if not any(empty.iterdir()):
            shutil.rmtree(empty)
    return written


def _build(app: Any) -> None:
    generate(Path(app.srcdir) / TARGET)


def setup(app: Any) -> dict[str, Any]:
    app.connect("builder-inited", _build)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
