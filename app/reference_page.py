"""The API reference page: the public names of the package, read from their docstrings.

The content comes from api_reference, which the tests check without Streamlit.
"""

import streamlit as st

import api_reference as ar


@st.cache_data(show_spinner="Reading the docstrings…")
def reference(module: str) -> ar.Reference:
    return ar.reference(module)


def show(entry: ar.Entry) -> None:
    st.code(entry.signature, language="python")
    if entry.bases:
        st.caption("Derived from " + ", ".join(f"`{base}`" for base in entry.bases))
    if entry.docstring:
        st.markdown(entry.docstring)
    for member in entry.members:
        st.markdown(f"##### `{member.name}`")
        st.code(member.signature, language="python")
        if member.docstring:
            st.markdown(member.docstring)
    if entry.attributes:
        st.markdown("Attributes: " + ", ".join(f"`{name}`" for name in entry.attributes))
    for base, names in entry.inherited:
        st.markdown(f"From `{base}`: " + ", ".join(f"`{name}`" for name in names))
    if entry.source:
        st.markdown(f"[Source]({entry.source})")


module = st.sidebar.radio("Module", list(ar.MODULES), captions=list(ar.MODULES.values()),
                          key="reference_module")
query = st.sidebar.text_input("Search", key="reference_query",
                              placeholder="A name, or words from its docstring").strip()
found = reference(module)

st.title("API reference")
st.caption(f"The public names of `{module}`, from their docstrings, as the published API "
           "reference has them.")
if not query:
    st.markdown(found.docstring)

groups = found.search(query)
if query and not groups:
    st.info(f"Nothing in `{module}` matches “{query}”.")
for heading, entries in groups:
    st.subheader(heading)
    for entry in entries:
        with st.expander(f"`{entry.name}` · {entry.kind}", expanded=bool(query)):
            show(entry)
