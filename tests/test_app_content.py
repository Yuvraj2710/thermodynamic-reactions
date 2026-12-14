"""The content of the documentation app, checked without Streamlit.

The app's model equations page turns a reaction setup into its equations, a symbol
table, a LaTeX document and a Python script, from app/model_equations.py. These
tests go through every setup the page offers: the equations are well formed, each
symbol names an argument or attribute of the package and, in a column, a field the
solver reads, and the scripts run. test_app.py drives the pages themselves, which
needs Streamlit.
"""

import inspect
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

import reactions as rx

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import model_equations as me

CPP = (ROOT / "cpp" / "src" / "ThermodynamicReaction.cpp").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def setups():
    return tuple(me.all_options())


@lru_cache(maxsize=None)
def distinct_sections():
    return tuple(dict.fromkeys(section for options in setups() for section in me.sections(options)))


def distinct_symbols():
    return tuple(dict.fromkeys(symbol for section in distinct_sections() for symbol in section.symbols))


def covering():
    """Each setting, reaction and mode, with each other choice varied from there one at a time."""
    found = {}
    for setting in me.SETTINGS:
        for reaction in me.choices("reaction", me.Options(setting=setting)):
            for mode in me.MODES:
                base = me.normalise(me.Options(setting=setting, reaction=reaction, mode=mode))
                found[base] = None
                for name in me.OPTION_NAMES[3:]:
                    for value in me.choices(name, base) or ():
                        found[me.normalise(replace(base, **{name: value}))] = None
    return list(found)


def balanced(tex):
    """Whether the braces of tex pair up, and its \\left with \\right, \\bigl with \\bigr
    and each \\begin with its \\end."""
    depth = 0
    for brace in re.findall(r"\\[{}]|[{}]", tex):
        if brace in "{}":
            depth += 1 if brace == "{" else -1
            if depth < 0:
                return False
    return (depth == 0
            and tex.count(r"\left") == tex.count(r"\right")
            and tex.count(r"\bigl") == tex.count(r"\bigr")
            and re.findall(r"\\begin\{(\w+)\}", tex) == re.findall(r"\\end\{(\w+)\}", tex))


def inline_math(text):
    """The $...$ pieces of a text, which has to pair its dollars and its backticks."""
    assert text.count("$") % 2 == 0, text
    assert text.count("`") % 2 == 0, text
    return text.split("$")[1::2]


def solver_fields(symbol):
    return [name for name in symbol.field.split(", ") if name]


def resolve(reference):
    """The object a symbol's Python reference names, and the argument it names, if any."""
    name, _, argument = reference.partition(":")
    first, *attributes = name.split(".")
    found = getattr(rx, first)
    for attribute in attributes:
        found = getattr(found, attribute)
    return found, argument


# ── the choices ──────────────────────────────────────────────────────────────

def test_every_setup_is_distinct_and_normalised():
    found = setups()
    assert len(set(found)) == len(found)
    assert all(me.normalise(options) == options for options in found)
    assert {options.setting for options in found} == set(me.SETTINGS)
    assert {options.reaction for options in found} == set(me.REACTIONS)


@pytest.mark.parametrize("given, expected", [
    (dict(setting="liquid", reaction="enzymatic"), dict(reaction="thermodynamic")),
    (dict(setting="bound", mode="equil"), dict(mode="kinetic")),
    (dict(setting="cross_phase", mode="equil"), dict(mode="kinetic")),
    (dict(setting="liquid", ionic_strength="fixed"), dict(ionic_strength="ideal")),
    (dict(setting="bound", activity="sit"), dict(activity="davies")),
    (dict(setting="batch", sections=True, heat_exchange=True),
     dict(sections=False, heat_exchange=False)),
    (dict(reaction="mass_action", mode="equil", equilibrium_constant="polynomial"),
     dict(mode="kinetic", equilibrium_constant="vant_hoff")),
    (dict(reaction="enzymatic", activity="sit", permittivity=False),
     dict(activity="davies", permittivity=True)),
])
def test_a_choice_that_does_not_apply_goes_back_to_its_default(given, expected):
    options = me.normalise(me.Options(**given))
    assert {name: getattr(options, name) for name in expected} == expected


def test_the_column_settings_leave_out_what_the_bridge_refuses():
    K, kf = rx.EquilibriumConstant(4.0), rx.RateConstantFixed(1.0)

    def model(reaction, **kwargs):
        return rx.ReactionModel([rx.Component("A"), rx.Component("B")], [reaction], **kwargs)

    kinetic = rx.ThermodynamicReaction("A <-> B", mode="kinetic", equilibrium_constant=K,
                                       rate_constant=kf)
    with pytest.raises(NotImplementedError, match="IonicStrengthFixed"):
        rx.to_simulator_reaction(model(kinetic, ionic_strength=rx.IonicStrengthFixed(150.0)))
    equil = rx.ThermodynamicReaction("A <-> B", mode="equil", equilibrium_constant=K)
    with pytest.raises(ValueError, match="mode='equil'"):
        rx.to_simulator_reaction(model(equil), bound=["A", "B"])

    columns = [options for options in setups() if options.column]
    assert {options.reaction for options in columns} == {"thermodynamic"}
    assert {options.ionic_strength_model for options in columns} == {None, "ideal", "background"}
    assert all(options.kinetic for options in columns if options.setting != "liquid")


# ── the equations ────────────────────────────────────────────────────────────

def test_the_equations_are_well_formed():
    for section in distinct_sections():
        for equation in section.equations:
            assert balanced(equation), equation
        for text in (section.text, section.after):
            for piece in inline_math(text):
                assert balanced(piece), piece
    for symbol in distinct_symbols():
        assert balanced(symbol.tex) and balanced(symbol.unit), symbol
        for piece in inline_math(symbol.meaning):
            assert balanced(piece), piece


def test_each_symbol_names_an_argument_or_attribute_of_the_package():
    named = [symbol for symbol in distinct_symbols() if symbol.python]
    assert len(named) > 50
    for symbol in named:
        found, argument = resolve(symbol.python)
        if argument:
            assert argument in inspect.signature(found).parameters, symbol.python


def test_each_solver_field_is_one_the_solver_reads():
    named = {name for symbol in distinct_symbols() for name in solver_fields(symbol)}
    assert len(named) > 15
    for name in named:
        assert f'"{name}"' in CPP, name


def test_a_column_script_writes_every_field_its_symbols_name():
    for options in (options for options in setups() if options.column):
        namespace, _, _ = me.run_script(me.python_script(options), main=False)
        written = me.solver_fields(namespace["group"])
        named = {name for symbol in me.symbols(options) for name in solver_fields(symbol)}
        assert named <= written, (options, named - written)


def test_the_symbol_table_has_a_row_for_each_symbol():
    for options in covering():
        table = me.symbol_table(options).splitlines()
        assert len(table) == 2 + len(me.symbols(options))
        columns = 5 if options.column else 4
        assert all(row.count(" | ") == columns - 1 for row in table[:1] + table[2:])


# ── the scripts ──────────────────────────────────────────────────────────────

def test_every_script_fits_in_100_columns():
    for options in setups():
        for line in me.python_script(options).splitlines():
            assert len(line) <= 100, (options, line)


def test_the_scripts_run_and_print_their_results():
    for options in covering():
        _, printed, _ = me.run_script(me.python_script(options))
        if options.column:
            assert printed.startswith("['"), options
            assert '"TYPE": "THERMODYNAMIC_REACTION"' in printed, options
        else:
            assert "mol/m³" in printed, options
        if options.setting == "energy_balance":
            assert re.search(r"T 29\d\.\d+ K", printed), (options, printed)


@pytest.mark.parametrize("activity", list(me.ACTIVITIES))
def test_a_kinetic_batch_comes_to_rest_where_the_equilibrium_script_does(activity):
    kinetic, _, _ = me.run_script(me.python_script(me.Options(activity=activity)))
    equil, _, _ = me.run_script(me.python_script(me.Options(activity=activity, mode="equil")))
    model, result = kinetic["model"], kinetic["result"]
    for name in ("HAc", "Ac-", "H+"):
        assert result.y[model.species_index[name], -1] == pytest.approx(equil["c"][name], rel=1e-6)


def test_a_script_reports_the_warnings_of_the_package():
    # Without a permittivity the activity model keeps its 25 °C coefficients, and says
    # so once the temperature programme takes the batch 20 K away from it
    options = me.Options(permittivity=False, programme=True)
    _, _, warnings = me.run_script(me.python_script(options))
    assert warnings and all(isinstance(message, str) for message in warnings)
    assert len(set(warnings)) == len(warnings)


# ── the LaTeX download ───────────────────────────────────────────────────────

def test_the_latex_is_ascii_but_for_a_few_letters():
    for options in covering():
        assert set(me.latex_document(options)) - set(map(chr, range(128))) <= set("°ü…")


def combined_latex():
    """One LaTeX document with every distinct section of every setup's document, and
    a single symbol table with every distinct row, so that one run compiles them all."""
    preamble = table_head = table_tail = ""
    chunks, rows = {}, {}
    for options in setups():
        head, body = me.latex_document(options).split(r"\maketitle", 1)
        preamble = head + r"\maketitle"
        first, *parts = body.rsplit(r"\end{document}", 1)[0].split(r"\section*{")
        chunks.setdefault(first, None)
        for part in (r"\section*{" + part for part in parts):
            if part.startswith(r"\section*{Symbols}"):
                start, rest = part.split("\\endhead\n", 1)
                table, end = rest.split(r"\bottomrule", 1)
                table_head, table_tail = start + "\\endhead\n", r"\bottomrule" + end
                rows.update(dict.fromkeys(table.splitlines()))
            else:
                chunks.setdefault(part, None)
    table = table_head + "\n".join(rows) + "\n" + table_tail
    return "\n".join([preamble, *chunks, table, r"\end{document}", ""])


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not found")
def test_every_part_of_the_latex_documents_compiles_within_the_margins(tmp_path):
    (tmp_path / "all.tex").write_text(combined_latex(), encoding="utf-8")
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "all.tex"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:]
    log = (tmp_path / "all.log").read_text(encoding="latin-1")
    assert re.findall(r"Overfull \\hbox.*", log) == []
