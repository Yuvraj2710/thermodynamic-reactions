"""Packaging: one version number, and a README that works where PyPI shows it."""

import re
from pathlib import Path

import reactions

ROOT = Path(__file__).resolve().parent.parent
REPO = "Yuvraj2710/thermodynamic-reactions"
IN_REPO = re.compile(
    rf"https://(?:github\.com/{REPO}/(?:blob|tree)/main|raw\.githubusercontent\.com/{REPO}/main)"
    r"/([^#]+)(?:#(.+))?$")


def without_code_blocks(path):
    return re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)


def prose(path):
    """A Markdown file without its code, where brackets are not links."""
    return re.sub(r"`[^`\n]*`", "", without_code_blocks(path))


def targets():
    """Every link and image target in the README, inline or by reference."""
    text = prose(ROOT / "README.md")
    return (re.findall(r"\]\(([^)\s]+)\)", text)
            + re.findall(r"^\[[^\]]+\]:\s*(\S+)", text, flags=re.M))


def anchors(path):
    """The anchors GitHub gives the headings of a Markdown file."""
    headings = re.findall(r"^#+\s+(.+?)\s*$", without_code_blocks(path), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def test_version_is_the_same_in_pyproject_and_the_package():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"$', text, flags=re.M).group(1) == reactions.__version__


def test_readme_links_are_absolute():
    # PyPI shows the README on its own, where a relative link or image points nowhere.
    found = targets()
    assert found
    assert [target for target in found if not target.startswith("https://")] == []


def test_readme_references_are_all_defined():
    text = prose(ROOT / "README.md")
    defined = {label.lower() for label in re.findall(r"^\[([^\]]+)\]:", text, flags=re.M)}
    used = {label.lower() for label in re.findall(r"\]\[([^\]]+)\]", text)}
    assert used
    assert used - defined == set()


def test_readme_links_into_the_repository_resolve():
    checked = 0
    for target in targets():
        match = IN_REPO.match(target)
        if not match:
            continue
        path, anchor = ROOT / match.group(1), match.group(2)
        assert path.exists(), target
        if anchor:
            assert anchor in anchors(path), target
        checked += 1
    assert checked


def test_readme_images_are_served_raw():
    # A github.com/.../blob/ address serves a web page around the picture, which
    # shows as a broken image; raw.githubusercontent.com serves the file itself.
    pictures = [target for target in targets()
                if target.lower().endswith((".png", ".svg", ".jpg", ".gif"))]
    assert pictures
    assert [target for target in pictures if "/blob/" in target] == []
