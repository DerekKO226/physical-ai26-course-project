"""MkDocs hooks for the project site (see mkdocs.yml).

The site source `website/` pulls in `report/` and `docs/` through symlinks, so
the Markdown files keep the relative links that work on GitHub. This hook fixes
the links that would break on the site:

- a link to a file that the site serves under another path (for example
  `../docs/rollout.md` written in `report/`, which the site serves as
  `guide/rollout.md`) is rewritten to the served path;
- a link to anything else in the repository (source files, `README.md`,
  folders, files excluded from the site) is rewritten to the file on GitHub.

GitHub links point at the commit being built (`GITHUB_SHA` in CI) or, when
that is not set, at `main`.

It also inserts a blank line before a list that directly follows a paragraph
or table line. GitHub renders such a list, Python-Markdown would merge it into
the paragraph.

Member roster: the site does not show member names or student IDs. A Markdown
table whose header has a "Student ID" column is dropped from the page, and the
names in its first column are removed wherever else they appear on that page:
"NAME (GitHub `x`)" becomes "GitHub `x`", "v2b (NAME)" becomes "v2b". The
source files keep the roster.
"""

from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path

LINK = re.compile(r"\]\(([^)\s]+)\)")
SKIP = ("http://", "https://", "mailto:", "#", "/", "data:")
LIST_ITEM = re.compile(r"^ {0,3}(?:[-*+]|\d+[.)]) +\S")
FENCE = re.compile(r"^\s*(?:```|~~~)")

_roots: dict[Path, str] = {}
_repo_root: Path | None = None
_repo_url = ""


def on_config(config, **kwargs):
    global _repo_root, _repo_url
    docs_dir = Path(config.docs_dir)
    _repo_root = Path(config.config_file_path).resolve().parent
    _repo_url = (config.repo_url or "").rstrip("/")
    _roots.clear()
    for entry in docs_dir.iterdir():
        _roots[entry.resolve()] = entry.name
    return config


def _served_path(target: Path) -> str | None:
    """Path relative to docs_dir that serves `target`, if any."""
    for real, name in _roots.items():
        if target == real:
            return name
        if real in target.parents:
            return posixpath.join(name, target.relative_to(real).as_posix())
    return None


def _github_url(target: Path) -> str | None:
    if not _repo_url or _repo_root is None:
        return None
    try:
        rel = target.relative_to(_repo_root).as_posix()
    except ValueError:
        return None
    ref = os.environ.get("GITHUB_SHA") or "main"
    kind = "tree" if target.is_dir() else "blob"
    return f"{_repo_url}/{kind}/{ref}/{rel}"


def _separate_lists(markdown: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in markdown.split("\n"):
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and out and LIST_ITEM.match(line):
            prev = out[-1]
            if prev.strip() and not LIST_ITEM.match(prev) and not prev[0].isspace():
                out.append("")
        out.append(line)
    return "\n".join(out)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _remove_roster(markdown: str) -> str:
    lines = markdown.split("\n")
    names: list[str] = []
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith("|") and "student id" in line.lower():
            j = i + 1
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                cell = _cells(lines[j])[0]
                if cell and set(cell) - set("-: "):
                    names.append(cell)
                j += 1
            i = j
            continue
        out.append(line)
        i += 1
    text = "\n".join(out)
    for name in names:
        n = re.escape(name)
        text = re.sub(rf"\s*\({n}\)", "", text)
        text = re.sub(rf"{n}\s*\(([^)]*)\)", r"\1", text)
        text = re.sub(n, "", text)
    return text


def on_page_markdown(markdown, page, files, **kwargs):
    src_real = Path(page.file.abs_src_path).resolve()
    page_dir = posixpath.dirname(page.file.src_uri)

    def fix(match: re.Match) -> str:
        link = match.group(1)
        if link.startswith(SKIP):
            return match.group(0)
        path, sep, frag = link.partition("#")
        if not path:
            return match.group(0)
        target = (src_real.parent / path).resolve()
        served = _served_path(target)
        if served is not None and files.get_file_from_path(served) is not None:
            new = posixpath.relpath(served, page_dir or ".")
        else:
            new = _github_url(target)
            if new is None:
                return match.group(0)
        return f"]({new}{sep}{frag})"

    return LINK.sub(fix, _separate_lists(_remove_roster(markdown)))
