"""The model equations page: pick a reaction setup in the sidebar and read its equations.

The content comes from model_equations, which the tests check without Streamlit.
"""

import streamlit as st

import model_equations as me

# The sidebar under its headings. The choices for an option depend only on those above it.
SIDEBAR = (
    ("Setting", ("setting", "programme", "heat_exchange", "sections")),
    ("Reaction", ("reaction", "mode", "rate_law", "ph_dependent")),
    ("Temperature dependence", ("equilibrium_constant", "rate_constant")),
    ("Activities", ("activity", "permittivity", "ionic_strength")),
)
LABELS = {
    "setting": "Where the reaction runs",
    "programme": "Temperature programme",
    "heat_exchange": "Heat exchange with the surroundings",
    "sections": "A temperature for each section",
    "reaction": "Reaction",
    "mode": "Mode",
    "rate_law": "Rate law",
    "ph_dependent": "Depends on pH",
    "equilibrium_constant": "Equilibrium constant",
    "rate_constant": "Rate constant",
    "activity": "Activity coefficients",
    "permittivity": "Follow the permittivity of water",
    "ionic_strength": "Ionic strength",
}
HELP = {
    "setting": "A batch is simulated by the package itself. In a column the solver carries "
               "the transport, and the package writes the reaction group it reads.",
    "programme": "Let the temperature rise during the run.",
    "heat_exchange": "Exchange heat with a bath or jacket, rather than run adiabatically.",
    "sections": "Give the column a temperature for each section of the simulation.",
    "reaction": "A column setting covers ThermodynamicReaction, the rate law the solver's "
                "reaction model has.",
    "mode": "A kinetic reaction runs at its rate; an equilibrium reaction holds its "
            "equilibrium at every moment. A reaction with bound states is kinetic only.",
    "ph_dependent": "Scale the rate by the active fraction of an enzyme with two ionisable "
                    "groups.",
    "permittivity": "Let the coefficients follow the permittivity of water with temperature, "
                    "rather than keep their values at 25 °C.",
    "ionic_strength": "A column takes no fixed ionic strength: the solver always adds the "
                      "composition to the background.",
}


def _remember(name: str) -> None:
    """Keep the visitor's choice, so that it comes back when a setting that rules it out goes."""
    st.session_state["setup"][name] = st.session_state[f"option_{name}"]


def _option(name: str, allowed: dict, values: dict):
    key = f"option_{name}"
    wanted = st.session_state["setup"].get(name, getattr(me.Options(), name))
    st.session_state[key] = wanted if wanted in allowed else next(iter(allowed))
    label = LABELS[name]
    if name == "rate_constant" and values["reaction"] == "mass_action":
        label = "Rate constants"
    common = dict(key=key, help=HELP.get(name), on_change=_remember, args=(name,))
    if allowed is me.BOOLEAN:
        return st.sidebar.toggle(label, **common)
    return st.sidebar.selectbox(label, list(allowed), format_func=allowed.get,
                                disabled=len(allowed) == 1, **common)


def setup() -> me.Options:
    """The setup the sidebar picks, with an option shown only where it applies."""
    st.session_state.setdefault("setup", {})
    defaults = me.Options()
    values: dict = {}
    for heading, names in SIDEBAR:
        shown = False
        for name in names:
            allowed = me.choices(name, me.Options(**values))
            if allowed is None:
                values[name] = getattr(defaults, name)
                continue
            if not shown:
                st.sidebar.subheader(heading)
                shown = True
            values[name] = _option(name, allowed, values)
    return me.normalise(me.Options(**values))


@st.cache_data(show_spinner=False)
def solver_group(script: str) -> dict:
    """The group a column script writes for the solver."""
    namespace, _, _ = me.run_script(script, main=False)
    return namespace["group"]


@st.cache_data(show_spinner="Running the script…")
def run(script: str) -> tuple[str, list[str]]:
    """What a batch script prints, and the warnings the package gives on the way."""
    _, printed, messages = me.run_script(script)
    return printed, messages


options = setup()

st.title("Model equations")
st.caption("Pick a setup in the sidebar. The page sets out the equations the package solves "
           "for it, the symbols with the arguments that give them, and a script that builds "
           "the model.")
st.markdown(me.summary(options))

left, middle, right = st.columns(3)
describe = left.toggle("Show equation description", value=True, key="show_description")
show_symbols = middle.toggle("Show symbol table", value=True, key="show_symbols")
show_assumptions = right.toggle("Show model assumptions", value=False, key="show_assumptions")

if show_assumptions:
    st.subheader("Assumptions")
    st.markdown("\n".join(f"- {text}" for text in me.assumptions(options)))

for section in me.sections(options):
    st.subheader(section.title)
    if describe and section.text:
        st.markdown(section.text)
    for equation in section.equations:
        st.latex(equation)
    if describe and section.after:
        st.markdown(section.after)

if show_symbols:
    st.subheader("Symbols")
    st.markdown(me.symbol_table(options))

found = me.references(options)
if found:
    st.subheader("References")
    st.markdown("\n".join(f"{number}. {text}" for number, text in enumerate(found, 1)))

st.subheader("The model in Python")
script = me.python_script(options)
st.code(script, language="python")
if options.column:
    st.markdown("The group `to_simulator_reaction` writes, which the solver reads:")
    st.json(solver_group(script))
elif st.button("Run it", key="run_script", icon=":material/play_arrow:"):
    printed, messages = run(script)
    st.code(printed, language=None)
    for message in messages:
        st.warning(message, icon=":material/warning:")

st.subheader("Downloads")
left, right, _ = st.columns([1, 1, 2])
left.download_button("The equations as LaTeX", me.latex_document(options),
                     file_name="reaction_model.tex", mime="application/x-tex",
                     icon=":material/download:", key="download_tex")
right.download_button("The script", script, file_name="reaction_model.py", mime="text/x-python",
                      icon=":material/download:", key="download_py")
