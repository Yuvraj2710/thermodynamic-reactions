"""The documentation app: its pages, driven by Streamlit's testing API, and its API
reference, read from the docstrings by pdoc.

Both need the app's requirements, app/requirements.txt, so these tests skip
themselves without them; CI runs them in a job of their own.
"""

import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pdoc")

from streamlit.testing.v1 import AppTest

import reactions as rx

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import api_reference as ar
import model_equations as me


def start():
    return AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()


def choose(at, name, value):
    widget = at.sidebar.selectbox(key=f"option_{name}")
    return widget.select(value).run()


def texts(at):
    return [element.value for element in at.main.markdown]


def equations(at):
    """The equations of the page, as given to st.latex, which wraps each in $$ lines."""
    return [re.fullmatch(r"\$\$\n(.*)\n\$\$", latex.value, flags=re.S).group(1)
            for latex in at.main.latex]


def expected_equations(options):
    return [equation for section in me.sections(options) for equation in section.equations]


def names(at):
    """The names the reference page lists, in order."""
    return [re.match(r"`([^`]+)`", expander.label).group(1) for expander in at.expander]


def reference_page():
    at = start()
    return at.switch_page("reference_page.py").run()


# ── the model equations page ─────────────────────────────────────────────────

def test_the_default_setup_renders_its_equations():
    at = start()
    assert not at.exception
    options = me.Options()
    assert at.title[0].value == "Model equations"
    assert me.summary(options) in texts(at)
    sections = me.sections(options)
    titles = [subheader.value for subheader in at.main.subheader]
    assert titles[:len(sections)] == [section.title for section in sections]
    assert equations(at) == expected_equations(options)
    assert at.code[0].value == me.python_script(options).rstrip("\n")
    assert len(at.get("download_button")) == 2


@pytest.mark.parametrize("setting", list(me.SETTINGS))
def test_each_setting_renders_its_equations(setting):
    at = choose(start(), "setting", setting)
    assert not at.exception
    assert equations(at) == expected_equations(me.normalise(me.Options(setting=setting)))


def test_the_sidebar_shows_an_option_only_where_it_applies():
    at = start()
    shown = {widget.key for widget in [*at.sidebar.selectbox, *at.sidebar.toggle]}
    assert shown == {"option_setting", "option_programme", "option_reaction", "option_mode",
                     "option_equilibrium_constant", "option_rate_constant", "option_activity",
                     "option_permittivity", "option_ionic_strength"}

    seen = set(shown)
    for name, value in [("reaction", "enzymatic"), ("setting", "energy_balance"),
                        ("setting", "liquid")]:
        choose(at, name, value)
        seen |= {widget.key for widget in [*at.sidebar.selectbox, *at.sidebar.toggle]}
    assert seen == {f"option_{name}" for name in me.OPTION_NAMES}


def test_a_choice_a_setting_rules_out_comes_back_with_a_setting_that_allows_it():
    at = choose(start(), "mode", "equil")
    choose(at, "setting", "bound")
    mode = at.sidebar.selectbox(key="option_mode")
    assert mode.value == "kinetic" and mode.disabled
    choose(at, "setting", "batch")
    assert at.sidebar.selectbox(key="option_mode").value == "equil"


def test_the_toggles_hide_the_descriptions_and_the_symbols_and_show_the_assumptions():
    at = start()
    options = me.Options()
    description, table = me.sections(options)[0].text, me.symbol_table(options)
    assumptions = "\n".join(f"- {text}" for text in me.assumptions(options))
    assert description in texts(at) and table in texts(at)
    assert assumptions not in texts(at)

    at.toggle(key="show_description").set_value(False).run()
    at.toggle(key="show_symbols").set_value(False).run()
    at.toggle(key="show_assumptions").set_value(True).run()
    assert description not in texts(at) and table not in texts(at)
    assert assumptions in texts(at)
    assert equations(at) == expected_equations(options)


def test_running_a_batch_script_shows_what_it_prints():
    at = start()
    at.button(key="run_script").click().run()
    _, printed, _ = me.run_script(me.python_script(me.Options()))
    assert at.code[-1].value == printed.rstrip("\n")


def test_running_a_script_shows_the_warnings_of_the_package():
    # Without a permittivity the activity model keeps its 25 °C coefficients, and says
    # so once the temperature programme takes the batch 20 K away from it
    at = start()
    at.sidebar.toggle(key="option_permittivity").set_value(False).run()
    at.sidebar.toggle(key="option_programme").set_value(True).run()
    at.button(key="run_script").click().run()
    assert any("298.15 K" in warning.value for warning in at.warning)


def test_a_column_setting_shows_the_group_its_script_writes():
    at = choose(start(), "setting", "cross_phase")
    assert not at.button
    namespace, _, _ = me.run_script(me.python_script(me.normalise(me.Options(setting="cross_phase"))),
                                    main=False)
    assert json.loads(at.json[0].value) == namespace["group"]


# ── the API reference page ───────────────────────────────────────────────────

def test_the_reference_page_lists_every_public_name_of_the_package():
    at = reference_page()
    assert not at.exception
    assert names(at) == list(rx.__all__)
    assert not any(expander.proto.expanded for expander in at.expander)


def test_a_search_lists_and_opens_what_matches():
    at = reference_page()
    at.sidebar.text_input(key="reference_query").input("arrhenius").run()
    assert "RateConstantArrhenius" in names(at)
    assert len(names(at)) < len(rx.__all__)
    assert all(expander.proto.expanded for expander in at.expander)

    at.sidebar.text_input(key="reference_query").input("no such words anywhere").run()
    assert names(at) == []
    assert "Nothing" in at.info[0].value


@pytest.mark.parametrize("module", ["reactions.common", "reactions.plots"])
def test_the_reference_page_shows_the_other_modules(module):
    at = reference_page()
    at.sidebar.radio(key="reference_module").set_value(module).run()
    assert not at.exception
    assert names(at) == [entry.name for entry in ar.reference(module).entries]


# ── the API reference, from pdoc ─────────────────────────────────────────────

@pytest.fixture(scope="module")
def package():
    return ar.reference("reactions")


def test_the_reference_has_the_public_names_in_order_under_known_headings(package):
    assert [entry.name for entry in package.entries] == list(rx.__all__)
    assert all(entry.group != ar.OTHER for entry in package.entries)


@pytest.mark.parametrize("module", list(ar.MODULES))
def test_signatures_drop_the_module_paths_of_the_package(module):
    for entry in ar.reference(module).entries:
        assert "reactions." not in entry.signature, entry.signature
        for member in entry.members:
            assert "reactions." not in member.signature, member.signature


@pytest.mark.parametrize("module", list(ar.MODULES))
def test_each_source_link_points_at_the_lines_that_define_the_name(module):
    for entry in ar.reference(module).entries:
        match = re.fullmatch(rf"{ar.REPOSITORY}/blob/main/(.+)#L(\d+)(?:-L(\d+))?", entry.source)
        assert match, (entry.name, entry.source)
        lines = (ROOT / match.group(1)).read_text(encoding="utf-8").splitlines()
        start = int(match.group(2))
        end = int(match.group(3) or start)
        defines = re.compile(rf"(?:class|def)\s+{entry.name}\b|{entry.name}\s*(?::[^=]*)?=")
        assert any(defines.match(line) for line in lines[start - 1:end]), entry.name


def test_a_search_matches_names_headings_and_docstrings(package):
    found = {entry.name for _, entries in package.search("rate laws") for entry in entries}
    assert {"MichaelisMenten", "HillRate"} <= found
    assert package.search("") == [(heading, list(entries)) for heading, entries in package.groups]
    assert package.search("no such words anywhere") == []


def test_common_lists_its_buffers_and_not_its_helpers():
    common = {entry.name: entry for entry in ar.reference("reactions.common").entries}
    assert {"water", "phosphate", "SIT_EPSILON", "autoionization"} <= set(common)
    assert not any(name.startswith("_") for name in common)
    assert common["phosphate"].signature == "phosphate: Component"
    assert "`H2PO4-`" in common["phosphate"].docstring
