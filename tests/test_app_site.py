"""The static build of the documentation app, which GitHub Pages serves.

app/build_site.py writes a page that runs the app in the browser with stlite and puts
beside it the files the page mounts. These tests read the build back: every script of
the app and module of the package is mounted with its content, each page of the app
has an address of its own, and the requirements and settings are the app's.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("tomllib")  # Python 3.11 on, which the docs workflow uses

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import build_site


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    output = tmp_path_factory.mktemp("site") / "app"
    build_site.build(output)
    return output


def mounted(page: str) -> dict:
    """The options `page` hands to stlite's mount."""
    return json.loads(re.search(r"mount\((\{.*\}), document\.getElementById", page, re.S)[1])


def test_site_mounts_every_script_and_module(site):
    files = mounted((site / "index.html").read_text())["files"]
    scripts = {f"app/{p.name}" for p in APP.glob("*.py") if p.name != "build_site.py"}
    modules = {f"reactions/{p.name}" for p in (ROOT / "reactions").glob("*.py")}
    assert set(files) == scripts | modules
    assert build_site.ENTRYPOINT in files
    for name, file in files.items():
        path, version = file["url"].split("?v=")
        content = (ROOT / name).read_bytes()
        assert (site / path).read_bytes() == content
        # A new build changes the address of every file whose content changed
        assert version == hashlib.sha256(content).hexdigest()[:12]


def test_each_page_has_an_address(site):
    addresses = re.findall(r'url_path="([^"]+)"', (APP / "streamlit_app.py").read_text())
    assert addresses == ["api-reference"]
    page = (site / "index.html").read_text()
    assert re.search(r"const pages = (\[.*\]);", page)[1] == json.dumps(addresses)
    for address in addresses:
        assert (site / f"{address}.html").read_text() == page


def test_requirements_are_the_apps_less_streamlit(site):
    requirements = mounted((site / "index.html").read_text())["requirements"]
    assert requirements == ["numpy>=1.24", "scipy>=1.10", "pdoc>=16,<17"]


def test_settings_are_the_apps(site):
    config = mounted((site / "index.html").read_text())["streamlitConfig"]
    assert config == {"theme.primaryColor": "#257de0", "browser.gatherUsageStats": False,
                      "client.toolbarMode": "viewer"}


def test_page_loads_one_pinned_stlite(site):
    page = (site / "index.html").read_text()
    urls = re.findall(r'"(https://[^"]+)"', page)
    assert urls == [f"{build_site.CDN}/stlite.css", f"{build_site.CDN}/stlite.js"]
    assert re.fullmatch(r"https://cdn\.jsdelivr\.net/npm/@stlite/browser@\d+\.\d+\.\d+/build",
                        build_site.CDN)


def test_build_leaves_the_rest_of_the_site(tmp_path, capsys):
    (tmp_path / "index.html").write_text("API reference")
    build_site.main([str(tmp_path / "app")])
    assert (tmp_path / "index.html").read_text() == "API reference"
    assert (tmp_path / "app" / "index.html").exists()
    assert f"stlite {build_site.STLITE}" in capsys.readouterr().err
