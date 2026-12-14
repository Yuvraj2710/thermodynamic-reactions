"""Build the documentation app into a static site that runs in the browser.

GitHub Pages serves files and runs no Python, so the site runs the app with stlite:
Streamlit on Pyodide, in the visitor's browser. The page fetches the app's scripts and
the `reactions` package as files and installs what app/requirements.txt asks for.

    python app/build_site.py site/app

builds the site into site/app. A browser runs it from a web server only, for example
``python -m http.server --directory site``, since a page opened from disk may not
fetch files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent

#: The stlite release the page loads, which comes with Streamlit 1.65.
STLITE = "1.13.0"
CDN = f"https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build"

#: The script Streamlit runs, as the page mounts it.
ENTRYPOINT = "app/streamlit_app.py"

#: Requirements stlite brings itself.
BUNDLED = {"streamlit"}

#: Settings for the site on top of .streamlit/config.toml: a visitor gets the menu of
#: someone viewing the app, without the developer's options.
SITE_CONFIG = {"client.toolbarMode": "viewer"}

#: Where the page finds the files it mounts, relative to itself.
FILES = "files"

PAGE = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
  <title>Thermodynamic reactions</title>
  <link rel="stylesheet" href="{cdn}/stlite.css">
</head>
<body>
  <div id="root"></div>
  <noscript>The documentation app runs Python in the browser, which needs JavaScript.</noscript>
  <script type="module">
    import {{ mount }} from "{cdn}/stlite.js";

    // stlite takes the address the page opens at as the app's own, and Streamlit picks
    // the page from what follows it. So mount at the app's address, then go back to a
    // page's, which a reload or a link may open: the site has a copy of this file there.
    const pages = {pages};
    const asked = new URL(location.href);
    const app = new URL(".", asked);
    app.search = asked.search;
    app.hash = asked.hash;
    history.replaceState(history.state, "", app);
    mount({options}, document.getElementById("root"));
    if (pages.includes(asked.pathname.slice(app.pathname.length))) {{
      history.replaceState(history.state, "", asked);
    }}
  </script>
</body>
</html>
"""


def sources() -> list[str]:
    """The files the app runs from, relative to the root of the repository."""
    scripts = [path for path in sorted(APP.glob("*.py")) if path.name != Path(__file__).name]
    package = sorted((ROOT / "reactions").glob("*.py"))
    return [path.relative_to(ROOT).as_posix() for path in scripts + package]


def pages() -> list[str]:
    """The address of each page of the app but the first, as streamlit_app.py sets it."""
    return re.findall(r'url_path="([^"]+)"', (ROOT / ENTRYPOINT).read_text())


def requirements() -> list[str]:
    """What app/requirements.txt asks for, less what stlite brings."""
    wanted = []
    for line in (APP / "requirements.txt").read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if requirement:
            name = re.match(r"[A-Za-z0-9_.-]+", requirement).group()
            if name.lower() not in BUNDLED:
                wanted.append(requirement)
    return wanted


def streamlit_config() -> dict:
    """The settings of .streamlit/config.toml and SITE_CONFIG, as stlite takes them."""
    path = ROOT / ".streamlit" / "config.toml"
    config = tomllib.loads(path.read_text()) if path.exists() else {}
    flat = {f"{section}.{name}": value
            for section, settings in config.items() for name, value in settings.items()}
    return flat | SITE_CONFIG


def url(name: str) -> str:
    """Where the page fetches a file: the hash of its content keeps a browser from
    mixing a file it holds from an older build with the newer ones."""
    digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()[:12]
    return f"{FILES}/{name}?v={digest}"


def options(files: list[str]) -> dict:
    """What the page hands to stlite's mount."""
    return {
        "entrypoint": ENTRYPOINT,
        "requirements": requirements(),
        "files": {name: {"url": url(name)} for name in files},
        "streamlitConfig": streamlit_config(),
    }


def _script(value) -> str:
    """`value` as JavaScript in an HTML script element."""
    return json.dumps(value, indent=2).replace("<", "\\u003c").replace("\n", "\n    ")


def page(files: list[str]) -> str:
    """The HTML of the page that runs the app."""
    return PAGE.format(cdn=CDN, pages=json.dumps(pages()), options=_script(options(files)))


def build(output: Path) -> list[str]:
    """Write the site into `output` and list the files the app runs from."""
    files = sources()
    for name in files:
        target = output / FILES / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    html = page(files)
    for name in ["index", *pages()]:
        (output / f"{name}.html").write_text(html)
    return files


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="the folder to write the site into")
    files = build(parser.parse_args(argv).output)
    print(f"Built the app from {len(files)} files with stlite {STLITE}.", file=sys.stderr)


if __name__ == "__main__":
    main()
