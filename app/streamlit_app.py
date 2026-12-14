"""The documentation app of thermodynamic-reactions.

    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

It documents the package in this checkout, whose folder it puts first on the path,
so it needs no install of the package itself. app/build_site.py builds it into a site
that runs in the browser, which GitHub Pages serves at
https://yuvraj2710.github.io/thermodynamic-reactions/app/.
"""

import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
for folder in (APP, APP.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import streamlit as st

import reactions

REPOSITORY = "https://github.com/Yuvraj2710/thermodynamic-reactions"
PYPI = "https://pypi.org/project/thermodynamic-reactions/"

st.set_page_config(page_title="Thermodynamic reactions", page_icon=":material/science:",
                   layout="wide")

page = st.navigation([
    st.Page("equations_page.py", title="Model equations", icon=":material/function:",
            default=True),
    st.Page("reference_page.py", title="API reference", icon=":material/menu_book:",
            url_path="api-reference"),
])
page.run()

st.sidebar.divider()
st.sidebar.caption(f"thermodynamic-reactions {reactions.__version__} · [Source]({REPOSITORY})"
                   f" · [PyPI]({PYPI})")
