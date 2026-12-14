"""The equations behind a reaction setup, for the documentation app.

Nothing here imports Streamlit, so the tests check it on its own. A visitor's
choices are an Options, and sections() turns them into the equations, each with
the symbols it uses. latex_document() and python_script() turn them into the two
downloads. Each symbol names the Python argument it is given as and, in a column,
the solver field the bridge writes it to. The tests check that both exist.
"""

from __future__ import annotations

import contextlib
import io
import math
import re
import textwrap
import threading
import warnings
from dataclasses import dataclass, fields, replace
from typing import Iterator, Optional

import numpy as np

R = 8.314462618  # J/(mol K), the gas constant the package uses
T_REF = 298.15   # K

SETTINGS = {
    "batch": "Batch at a set temperature",
    "energy_balance": "Batch with an energy balance",
    "liquid": "Column: in the liquid",
    "bound": "Column: among bound states",
    "cross_phase": "Column: between liquid and bound states",
}
COLUMN = ("liquid", "bound", "cross_phase")
REACTIONS = {
    "thermodynamic": "ThermodynamicReaction",
    "mass_action": "MassActionReaction",
    "enzymatic": "EnzymaticReaction",
}
MODES = {"kinetic": "Kinetic", "equil": "Equilibrium"}
RATE_LAWS = {"michaelis_menten": "Michaelis-Menten", "hill": "Hill"}
EQUILIBRIUM_CONSTANTS = {
    "fixed": "Fixed",
    "vant_hoff": "Van't Hoff",
    "vant_hoff_cp": "Van't Hoff with heat capacity",
    "polynomial": "Polynomial in T",
    "tabulated": "Tabulated",
}
RATE_CONSTANTS = {
    "fixed": "Fixed",
    "arrhenius": "Arrhenius",
    "polynomial": "Polynomial in T",
    "tabulated": "Tabulated",
}
ACTIVITIES = {
    "ideal": "Ideal",
    "debye_huckel": "Extended Debye-Hückel",
    "davies": "Davies",
    "sit": "SIT",
}
IONIC_STRENGTHS = {
    "ideal": "From the composition",
    "background": "Composition plus a background",
    "fixed": "Fixed",
}
BOOLEAN = {False: "No", True: "Yes"}


@dataclass(frozen=True)
class Options:
    """A reaction setup as the visitor picks it. Choices that do not apply are ignored."""

    setting: str = "batch"
    reaction: str = "thermodynamic"
    mode: str = "kinetic"
    rate_law: str = "michaelis_menten"
    ph_dependent: bool = False
    equilibrium_constant: str = "vant_hoff"
    rate_constant: str = "arrhenius"
    activity: str = "davies"
    permittivity: bool = True
    ionic_strength: str = "ideal"
    programme: bool = False
    heat_exchange: bool = False
    sections: bool = False

    @property
    def column(self) -> bool:
        return self.setting in COLUMN

    @property
    def kinetic(self) -> bool:
        return self.reaction != "thermodynamic" or self.mode == "kinetic"

    @property
    def has_equilibrium_constant(self) -> bool:
        return self.reaction == "thermodynamic"

    @property
    def has_rate_constant(self) -> bool:
        return self.reaction == "mass_action" or (
            self.reaction == "thermodynamic" and self.mode == "kinetic")

    @property
    def uses_activities(self) -> bool:
        return self.reaction == "thermodynamic" or (
            self.reaction == "enzymatic" and self.ph_dependent)

    @property
    def activity_model(self) -> str:
        """The activity model in effect: bound states alone are always ideal."""
        if not self.uses_activities or self.setting == "bound":
            return "ideal"
        return self.activity

    @property
    def ionic_strength_model(self) -> Optional[str]:
        """The ionic strength model, or None where no activity coefficient needs one."""
        return None if self.activity_model == "ideal" else self.ionic_strength


OPTION_NAMES = tuple(f.name for f in fields(Options))


def _only(choices: dict, *keys) -> dict:
    return {key: choices[key] for key in keys}


def choices(name: str, options: Options) -> Optional[dict]:
    """The choices for one option, given the options before it, or None where it does not apply.

    A column setting offers ThermodynamicReaction alone, the rate law the solver's
    reaction model has. It offers neither the equilibrium mode for a reaction with
    bound states nor a fixed ionic strength, which the bridge refuses.
    """
    if name == "setting":
        return SETTINGS
    if name == "reaction":
        return _only(REACTIONS, "thermodynamic") if options.column else REACTIONS
    if name == "mode":
        if options.reaction != "thermodynamic":
            return None
        return _only(MODES, "kinetic") if options.setting in ("bound", "cross_phase") else MODES
    if name in ("rate_law", "ph_dependent"):
        if options.reaction != "enzymatic":
            return None
        return RATE_LAWS if name == "rate_law" else BOOLEAN
    if name == "equilibrium_constant":
        return EQUILIBRIUM_CONSTANTS if options.has_equilibrium_constant else None
    if name == "rate_constant":
        return RATE_CONSTANTS if options.has_rate_constant else None
    if name == "activity":
        return ACTIVITIES if options.uses_activities and options.setting != "bound" else None
    if name == "permittivity":
        return BOOLEAN if options.activity_model != "ideal" else None
    if name == "ionic_strength":
        if options.activity_model == "ideal":
            return None
        return _only(IONIC_STRENGTHS, "ideal", "background") if options.column else IONIC_STRENGTHS
    if name == "programme":
        return BOOLEAN if options.setting == "batch" else None
    if name == "heat_exchange":
        return BOOLEAN if options.setting == "energy_balance" else None
    if name == "sections":
        return BOOLEAN if options.column else None
    raise ValueError(f"No option is called {name!r}")


def normalise(options: Options) -> Options:
    """options with each choice that does not apply at its default, and the others allowed.

    A choice the options before it rule out falls back to the first one they allow.
    """
    defaults = Options()
    values: dict = {}
    for name in OPTION_NAMES:
        allowed = choices(name, replace(defaults, **values))
        value = getattr(options, name)
        if allowed is None:
            value = getattr(defaults, name)
        elif value not in allowed:
            value = next(iter(allowed))
        values[name] = value
    return Options(**values)


def all_options() -> Iterator[Options]:
    """Every distinct setup the choices allow."""
    defaults = Options()

    def extend(values: dict, index: int) -> Iterator[Options]:
        if index == len(OPTION_NAMES):
            yield Options(**values)
            return
        name = OPTION_NAMES[index]
        allowed = choices(name, replace(defaults, **values))
        for value in (allowed if allowed is not None else [getattr(defaults, name)]):
            yield from extend({**values, name: value}, index + 1)

    yield from extend({}, 0)


# ── equations ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Symbol:
    """A symbol of the equations and where its value comes from.

    python is "Name:argument" for an argument of a class or function, or a dotted
    name for an attribute, method or object; field names the solver fields it is
    written to, separated by commas.
    """

    tex: str
    meaning: str
    unit: str = ""
    python: str = ""
    field: str = ""


@dataclass(frozen=True)
class Section:
    """A group of equations, with the text around them and the symbols they use."""

    title: str
    text: str
    equations: tuple[str, ...]
    symbols: tuple[Symbol, ...] = ()
    after: str = ""


U_C = r"\mathrm{mol\,m^{-3}}"
U_RATE = r"\mathrm{mol\,m^{-3}\,s^{-1}}"
U_K = r"\mathrm{K}"
U_H = r"\mathrm{J\,mol^{-1}}"
U_S = r"\mathrm{J\,mol^{-1}\,K^{-1}}"

SYMBOL_R = Symbol("R", "gas constant, 8.314462618", U_S)
SYMBOL_K = Symbol(r"K_j", "equilibrium constant of reaction $j$", "",
                  "ThermodynamicReaction:equilibrium_constant", "THERMO_KEQ")
SYMBOL_Q = Symbol(r"Q_j", r"reaction quotient, $\prod_i a_i^{\nu_{ij}}$")
SYMBOL_A = Symbol(r"a_i", "activity of species $i$")
SYMBOL_T = Symbol("T", "temperature", U_K, "simulate:T")
SYMBOL_L = Symbol("L", "conserved totals: its rows span the left null space of $S = (\\nu_{ij})$",
                  "", "ReactionModel.check_conservation")


def _reaction_class(o: Options) -> str:
    return REACTIONS[o.reaction]


def _phase_fields(o: Options, liquid: str) -> str:
    """The solver fields of a matrix with a liquid and a bound-state part, as the setting uses them."""
    return {"liquid": liquid, "bound": liquid + "_SOLID",
            "cross_phase": f"{liquid}, {liquid}_SOLID"}.get(o.setting, "")


def _stoichiometry_symbols(o: Options) -> tuple[Symbol, ...]:
    cls = _reaction_class(o)
    symbols = [Symbol(r"\nu_{ij}", "stoichiometric coefficient of species $i$ in reaction $j$",
                      "", f"{cls}:stoichiometry", _phase_fields(o, "THERMO_STOICHIOMETRY"))]
    if o.reaction != "enzymatic":
        fwd, bwd = (("MassActionReaction:exponent_fwd", "MassActionReaction:exponent_bwd")
                    if o.reaction == "mass_action" else ("", ""))
        symbols += [
            Symbol(r"e^{\mathrm{f}}_{ij}", "forward exponent", "", fwd,
                   _phase_fields(o, "THERMO_EXPONENTS_FWD")),
            Symbol(r"e^{\mathrm{b}}_{ij}", "backward exponent", "", bwd,
                   _phase_fields(o, "THERMO_EXPONENTS_BWD")),
        ]
    return tuple(symbols)


def _rate_symbol(o: Options) -> Symbol:
    return Symbol(r"\varphi_j", "rate of reaction $j$", U_RATE, f"{_reaction_class(o)}.flux")


def _temperature_text(o: Options) -> str:
    if o.programme:
        return ("The temperature follows a programme $T(t)$, given to `simulate` as a function "
                "`T=`, and every constant that depends on temperature follows it.")
    return "The temperature is a constant $T$, given to `simulate` as `T=`."


def _batch_balances(o: Options) -> Section:
    held = Symbol(r"\hat{c}_k", "concentration of a prescribed species", U_C, "simulate:prescribed")
    common = (Symbol("c_i", "concentration of species $i$; at the start, `c0`", U_C, "simulate:c0"),
              Symbol("t", "time", r"\mathrm{s}", "simulate:t_span"))
    prescribed = r"c_k(t) = \hat{c}_k(t) \quad \text{for each prescribed species } k"
    energy = o.setting == "energy_balance"
    after = ("The temperature follows the energy balance below." if energy
             else _temperature_text(o))
    if o.kinetic:
        return Section(
            "Mass balances",
            "A well-mixed batch of constant volume holds $N$ species and $M$ reactions. Each "
            "species that is not prescribed changes at the net rate of the reactions it takes "
            "part in. `simulate` integrates the balances.",
            (r"\frac{\mathrm{d}c_i}{\mathrm{d}t} = \sum_{j=1}^{M} \nu_{ij}\,\varphi_j(\mathbf{c}, T),"
             r" \qquad i = 1, \dots, N",
             prescribed),
            common + (_rate_symbol(o), held) + (() if energy else (SYMBOL_T,)),
            after,
        )
    return Section(
        "Mass balances",
        "A well-mixed batch of constant volume holds $N$ species and $M$ reactions. An "
        "equilibrium reaction has no rate law of its own: it shifts at whatever rate $r_j$ "
        "keeps its equilibrium condition satisfied, so the balances are differential-"
        "algebraic. The composition stays on the equilibrium and keeps the totals the "
        "reactions conserve. `simulate` integrates them, and `solve_equilibrium` finds the "
        "equilibrium at one temperature.",
        (r"\frac{\mathrm{d}c_i}{\mathrm{d}t} = \sum_{j=1}^{M} \nu_{ij}\, r_j, \qquad "
         r"0 = \ln Q_j(\mathbf{a}) - \ln K_j(T)",
         r"L\,\mathbf{c}(t) = L\,\mathbf{c}(0), \qquad L\,S = 0",
         prescribed),
        common + (Symbol("r_j", "rate at which equilibrium reaction $j$ shifts", U_RATE),
                  SYMBOL_L, held) + (() if energy else (SYMBOL_T,)),
        after,
    )


def _column_balances(o: Options) -> Section:
    if o.setting == "liquid":
        if o.kinetic:
            equations = (r"r_i = \sum_{j=1}^{M} \nu_{ij}\,\varphi_j(\mathbf{c})",)
            text = ("The column solver carries the transport, and the reaction adds a source "
                    "term $r_i$ to the mass balance of the liquid its group belongs to: a "
                    "`liquid_reaction_XXX` group of the unit for its bulk liquid, or of a "
                    "particle type for the liquid in its pores.")
            symbols = (Symbol("r_i", "source term of species $i$", U_RATE),
                       Symbol("c_i", "concentration of species $i$ in the liquid", U_C))
        else:
            equations = (r"0 = \ln Q_j(\mathbf{a}) - \ln K_j",)
            text = ("The column solver carries the transport. With `IS_KINETIC` set to 0 the "
                    "reaction is an algebraic constraint on the liquid of its group, which the "
                    "solver imposes through its conserved-moiety reformulation; it works in the "
                    "liquid only.")
            symbols = (Symbol("c_i", "concentration of species $i$ in the liquid", U_C),)
        return Section("Source term in the column", text, equations, symbols)

    bound_state = Symbol("q_k", "concentration of bound state $k$, per solid volume", U_C)
    bound_coefficient = Symbol(r"\nu^{\mathrm{s}}_{kj}",
                               "stoichiometric coefficient of bound state $k$ in reaction $j$",
                               "", f"{_reaction_class(o)}:stoichiometry",
                               "THERMO_STOICHIOMETRY_SOLID")
    if o.setting == "bound":
        return Section(
            "Source term in the column",
            "The reaction runs among the bound states of a particle type, in a "
            "`solid_reaction_XXX` group, and adds to the balance of each bound state. Both "
            "sides of the balance are in the solid, so no volume ratio enters.",
            (r"r^{\mathrm{s}}_k = \sum_{j=1}^{M} \nu^{\mathrm{s}}_{kj}\,\varphi_j(\mathbf{q})",),
            (Symbol(r"r^{\mathrm{s}}_k", "source term of bound state $k$", U_RATE),
             bound_state, bound_coefficient),
        )
    return Section(
        "Source term in the column",
        "The reaction runs between the liquid in the pores of a particle type and its bound "
        "states, in a `cross_phase_reaction_XXX` group. Its rate is per liquid volume and a "
        "bound state is held per solid volume, so the bound rows carry the phase ratio "
        "$\\beta$: the moles the liquid gives up are those the bound states take up.",
        (r"r_i = \sum_{j=1}^{M} \nu_{ij}\,\varphi_j(\mathbf{c}, \mathbf{q}), \qquad "
         r"r^{\mathrm{s}}_k = \beta \sum_{j=1}^{M} \nu^{\mathrm{s}}_{kj}\,\varphi_j(\mathbf{c}, \mathbf{q})",
         r"\beta = \frac{V^{\mathrm{l}}}{V^{\mathrm{s}}} = \frac{\varepsilon_{\mathrm{p}}}{1 - \varepsilon_{\mathrm{p}}}"),
        (Symbol("r_i", "source term of species $i$ in the liquid", U_RATE),
         Symbol(r"r^{\mathrm{s}}_k", "source term of bound state $k$", U_RATE),
         Symbol("c_i", "concentration of species $i$ in the pore liquid", U_C),
         bound_state, bound_coefficient,
         Symbol(r"\beta", "phase ratio, liquid volume per solid volume", "",
                "to_simulator_reaction:phase_ratio", "THERMO_PHASE_RATIO"),
         Symbol(r"\varepsilon_{\mathrm{p}}", "particle porosity")),
        "In a stirred tank whose particles are in rapid equilibrium with its liquid, "
        "$\\beta = V^{\\mathrm{l}} / (V^{\\mathrm{s}} d_j)$ instead, for as long as the liquid "
        "volume stays where it started.",
    )


def _column_temperature(o: Options) -> Section:
    temperature = Symbol("T", "operating temperature", U_K, "to_simulator_reaction:T",
                         "THERMO_TEMPERATURE")
    constants = r"K_j" if not o.kinetic else r"K_j \text{ and } k_{f,j}"
    if o.sections:
        return Section(
            "Temperature",
            "The solver has no energy balance, so the temperature is a setting. With one "
            "temperature for each section of the simulation, `to_simulator_reaction` evaluates "
            f"${constants}$ at each and writes the values section by section; the simulation "
            "needs as many sections as there are temperatures.",
            ((r"K_j^{(s)} = K_j\bigl(T^{(s)}\bigr), \qquad k_{f,j}^{(s)} = k_{f,j}\bigl(T^{(s)}\bigr),"
              r" \qquad s = 1, \dots, n_{\mathrm{sec}}") if o.kinetic else
             r"K_j^{(s)} = K_j\bigl(T^{(s)}\bigr), \qquad s = 1, \dots, n_{\mathrm{sec}}",),
            (replace(temperature, tex="T^{(s)}", meaning="temperature of section $s$"),),
        )
    return Section(
        "Temperature",
        "The solver has no energy balance, so the temperature is a setting: "
        f"`to_simulator_reaction` evaluates ${constants}$ at it and writes them as numbers.",
        ((r"K_j = K_j(T), \qquad k_{f,j} = k_{f,j}(T)") if o.kinetic else r"K_j = K_j(T)",),
        (temperature,),
    )


def _energy_balance(o: Options) -> Section:
    exchange = r" + \frac{UA}{V}\,\bigl(T_{\mathrm{s}} - T\bigr)" if o.heat_exchange else ""
    equations = [
        r"\rho C_p\,\frac{\mathrm{d}T}{\mathrm{d}t} = -\sum_{j=1}^{M} \Delta_{\mathrm{r}} H_j(T)\, r_j"
        + exchange,
        r"\rho C_p = \sum_{k \in \text{solvents}} x_k\,\frac{\rho_k}{M_k}\,C_{p,k}",
    ]
    symbols = [
        Symbol(r"\rho C_p", "heat capacity per volume", r"\mathrm{J\,m^{-3}\,K^{-1}}",
               "ReactionModel.volumetric_heat_capacity"),
        Symbol("x_k", "volume fraction of solvent $k$", "", "simulate:solvent_composition"),
        Symbol(r"C_{p,k}", "molar heat capacity of solvent $k$", U_S, "Solvent:heat_capacity"),
        Symbol(r"\rho_k", "density of solvent $k$", r"\mathrm{kg\,m^{-3}}", "Solvent:density"),
        Symbol("M_k", "molar mass of solvent $k$", r"\mathrm{kg\,mol^{-1}}", "Solvent:molar_mass"),
        Symbol(r"T(0)", "starting temperature", U_K, "simulate:T"),
    ]
    text = ("Temperature becomes a state of the batch, starting from `T`. The solvents give "
            "the heat capacity, dilute solutes none, and each reaction gives off its "
            "reaction enthalpy as it runs.")
    if o.kinetic:
        equations.append(r"r_j = \varphi_j(\mathbf{c}, T)")
        symbols.append(Symbol("r_j", "rate of reaction $j$", U_RATE))
    else:
        equations.append(
            r"\frac{\partial g_j}{\partial \mathbf{c}} \cdot \frac{\mathrm{d}\mathbf{c}}{\mathrm{d}t}"
            r" + \frac{\partial g_j}{\partial T}\,\frac{\mathrm{d}T}{\mathrm{d}t} = 0, \qquad "
            r"g_j = \ln Q_j(\mathbf{a}) - \ln K_j(T)")
        text += (" An equilibrium reaction shifts as the temperature moves its constraint, at the "
                 "rate $r_j$ that keeps $g_j = 0$, and the heat of that shift counts: it acts as a "
                 "heat capacity of its own.")
    if o.reaction == "thermodynamic":
        equations.append(r"\Delta_{\mathrm{r}} H_j(T) = R\,T^2\,\frac{\mathrm{d}\ln K_j}{\mathrm{d}T}")
        symbols += [Symbol(r"\Delta_{\mathrm{r}} H_j", "reaction enthalpy", U_H,
                           "ThermodynamicReaction.reaction_enthalpy"), SYMBOL_R]
    elif o.reaction == "mass_action":
        equations.append(r"\Delta_{\mathrm{r}} H_j(T) = R\,T^2\,\frac{\mathrm{d}}{\mathrm{d}T}"
                         r"\ln\frac{k_{f,j}(T)}{k_{r,j}(T)}")
        text += (" A mass-action reaction takes its enthalpy from the temperature dependence of "
                 "$k_f/k_r$, unless it is given as `enthalpy=`.")
        symbols += [Symbol(r"\Delta_{\mathrm{r}} H_j", "reaction enthalpy", U_H,
                           "MassActionReaction:enthalpy"), SYMBOL_R]
    else:
        text += (" A rate law carries no thermodynamics, so the reaction enthalpy is given as "
                 "`enthalpy=`.")
        symbols.append(Symbol(r"\Delta_{\mathrm{r}} H_j", "reaction enthalpy", U_H,
                              "EnzymaticReaction:enthalpy"))
    if o.heat_exchange:
        symbols += [Symbol("UA/V", "heat exchanged per volume and kelvin of difference",
                           r"\mathrm{W\,m^{-3}\,K^{-1}}", "simulate:heat_transfer"),
                    Symbol(r"T_{\mathrm{s}}", "temperature of the bath or jacket", U_K,
                           "simulate:T_surroundings")]
        after = ("`simulate(..., solvent_composition=...)` turns the balance on, `heat_transfer` "
                 "gives $UA/V$, and `T_surroundings` gives $T_{\\mathrm{s}}$, a number or a "
                 "programme, which defaults to the starting temperature.")
    else:
        after = ("`simulate(..., solvent_composition=...)` turns the balance on. Without "
                 "`heat_transfer` the batch is adiabatic.")
    return Section("Energy balance", text, tuple(equations), tuple(symbols), after)


def _rate_law(o: Options) -> Section:
    exponents = (r"e^{\mathrm{f}}_{ij} = \max(-\nu_{ij}, 0), \qquad "
                 r"e^{\mathrm{b}}_{ij} = \max(\nu_{ij}, 0)")
    if o.reaction == "thermodynamic" and o.kinetic:
        return Section(
            "Reaction rate",
            "Mass action in activities. The backward rate constant is not a parameter of its "
            "own: it is $k_{f,j}/K_j$, so the rate vanishes exactly where the reaction quotient "
            "$Q_j$ reaches $K_j$, and detailed balance holds by construction.",
            (r"\varphi_j = k_{f,j}(T) \prod_{i} a_i^{\,e^{\mathrm{f}}_{ij}} - "
             r"\frac{k_{f,j}(T)}{K_j(T)} \prod_{i} a_i^{\,e^{\mathrm{b}}_{ij}}",
             r"Q_j = \prod_{i} a_i^{\,\nu_{ij}}",
             exponents),
            (_rate_symbol(o),
             Symbol(r"k_{f,j}", "forward rate constant", U_RATE,
                    "ThermodynamicReaction:rate_constant", "THERMO_KFWD" if o.column else ""),
             replace(SYMBOL_K, field=SYMBOL_K.field if o.column else ""), SYMBOL_Q, SYMBOL_A)
            + _stoichiometry_symbols(o),
            "The reaction string, such as `\"HAc <-> Ac- + H+\"`, gives the stoichiometric "
            "coefficients $\\nu_{ij}$: negative for the reactants, positive for the products. "
            "`mode=\"kinetic\"` takes both constants.",
        )
    if o.reaction == "thermodynamic":
        return Section(
            "Equilibrium condition",
            "An equilibrium reaction has no rate law: it holds its reaction quotient at the "
            "equilibrium constant at every moment. `mode=\"equil\"` takes only the "
            "equilibrium constant.",
            (r"\ln Q_j(\mathbf{a}) = \sum_{i} \nu_{ij} \ln a_i = \ln K_j(T)",),
            (replace(SYMBOL_K, field=SYMBOL_K.field if o.column else ""), SYMBOL_Q, SYMBOL_A)
            + _stoichiometry_symbols(o)[:1],
            "The reaction string, such as `\"HAc <-> Ac- + H+\"`, gives the stoichiometric "
            "coefficients $\\nu_{ij}$: negative for the reactants, positive for the products."
            + (" The solver reads `IS_KINETIC` 0 for it, and `THERMO_KFWD` cancels out of the "
               "constraint." if o.column else ""),
        )
    if o.reaction == "mass_action":
        return Section(
            "Reaction rate",
            "Mass action in concentrations, with forward and backward rate constants of their "
            "own. Nothing ties $k_{f,j}/k_{r,j}$ to an equilibrium constant, and activities do "
            "not enter. A reaction written with `->` runs one way, without the backward term.",
            (r"\varphi_j = k_{f,j}(T) \prod_{i} c_i^{\,e^{\mathrm{f}}_{ij}} - "
             r"k_{r,j}(T) \prod_{i} c_i^{\,e^{\mathrm{b}}_{ij}}",
             exponents),
            (_rate_symbol(o),
             Symbol(r"k_{f,j}", "forward rate constant, in $\\mathrm{(mol\\,m^{-3})^{1-n}\\,s^{-1}}$ "
                    "for a forward order $n$", "", "MassActionReaction:kf"),
             Symbol(r"k_{r,j}", "backward rate constant", "", "MassActionReaction:kr"))
            + _stoichiometry_symbols(o),
            "The exponents default to these; `exponent_fwd` and `exponent_bwd` give others.",
        )
    base = (r"v = \frac{V_{\max}\, c_S}{K_m + c_S}" if o.rate_law == "michaelis_menten"
            else r"v = \frac{V_{\max}\, c_S^{\,n}}{K_m^{\,n} + c_S^{\,n}}")
    law = "MichaelisMenten" if o.rate_law == "michaelis_menten" else "HillRate"
    symbols = [_rate_symbol(o),
               Symbol("v", "rate of the rate law", U_RATE, "EnzymaticReaction:rate"),
               Symbol(r"V_{\max}", "maximum rate", U_RATE, f"{law}:Vmax"),
               Symbol("K_m", "substrate concentration at half the maximum rate", U_C, f"{law}:Km"),
               Symbol("c_S", "concentration of the substrate", U_C, f"{law}:substrate")]
    if o.rate_law == "hill":
        symbols.append(Symbol("n", "Hill coefficient", "", "HillRate:n"))
    symbols += _stoichiometry_symbols(o)
    text = ("A saturation rate law sets the rate from the concentration $c_S$ of the substrate. "
            "The reaction runs until the substrate is used up, and has no equilibrium.")
    if not o.ph_dependent:
        return Section("Reaction rate", text, (r"\varphi_j = v", base), tuple(symbols))
    symbols += [
        Symbol(r"f", "active fraction of the enzyme", "", "BellModulator.factor"),
        Symbol(r"\mathrm{p}K_{a1}", "lower pKa of the enzyme", "", "BellModulator:pKa1"),
        Symbol(r"\mathrm{p}K_{a2}", "upper pKa of the enzyme", "", "BellModulator:pKa2"),
        Symbol(r"a_{\mathrm{H^+}}", "activity of the proton species", "",
               "BellModulator:proton_species"),
    ]
    return Section(
        "Reaction rate",
        text + " `ModulatedRate` scales it by the active fraction $f$ of an enzyme with two "
        "ionisable groups, from `BellModulator`: the enzyme works only in its intermediate "
        "protonation state, so $f$ peaks between the two pKa values.",
        (r"\varphi_j = f(\mathrm{pH})\, v", base,
         r"f(\mathrm{pH}) = \frac{1}{1 + 10^{\,\mathrm{p}K_{a1} - \mathrm{pH}} + "
         r"10^{\,\mathrm{pH} - \mathrm{p}K_{a2}}}, \qquad \mathrm{pH} = -\log_{10} a_{\mathrm{H^+}}"),
        tuple(symbols),
    )


def _activities(o: Options) -> Section:
    gamma = Symbol(r"\gamma_i", "activity coefficient of species $i$", "",
                   "ReactionModel:activity_coefficient",
                   "THERMO_ACTIVITY_MODEL" if o.column else "")
    reference = Symbol(r"c^{\circ}_i", "reference concentration of species $i$", U_C,
                       "Species.c_ref", "THERMO_CREF" if o.column else "")
    liquid = r"a_i = \gamma_i\,\frac{c_i}{c^{\circ}_i}"
    ideal = (r"\gamma_i = 1",) if o.activity_model == "ideal" else ()
    q_reference = Symbol(r"q^{\circ}_k", "reference concentration of bound state $k$", U_C,
                         "Species.c_ref", "THERMO_CREF_SOLID")
    bound_state = Symbol("q_k", "concentration of bound state $k$, per solid volume", U_C)
    if o.setting == "bound":
        return Section(
            "Activities",
            "A bound state has an ideal activity, referred to $q^{\\circ}_k$, and no charge.",
            (r"a_k = \frac{q_k}{q^{\circ}_k}",),
            (SYMBOL_A, bound_state, q_reference),
            "`to_simulator_reaction` writes each bound species' `c_ref` as $q^{\\circ}_k$.",
        )
    if o.setting == "cross_phase":
        return Section(
            "Activities",
            "Rates are written in activities. A species in the liquid is referred to "
            "1 mol/L and corrected by its activity coefficient; a bound state has an ideal "
            "activity and no charge.",
            (liquid + r", \qquad c^{\circ}_i = 1000\ \mathrm{mol\,m^{-3}}",
             r"a_k = \frac{q_k}{q^{\circ}_k}, \qquad q^{\circ}_k = \beta\, c^{\circ}_k") + ideal,
            (SYMBOL_A, gamma, reference, bound_state, q_reference),
            "The Python model holds a bound species per liquid volume, as a batch of both "
            "phases has to for its balances to close, so the bridge writes "
            "$q^{\\circ}_k = \\beta\\,c^{\\circ}_k$.",
        )
    if o.column:
        return Section(
            "Activities",
            "Rates and equilibrium conditions are written in activities: concentrations "
            "referred to 1 mol/L and corrected by an activity coefficient.",
            (liquid + r", \qquad c^{\circ}_i = 1000\ \mathrm{mol\,m^{-3}}",) + ideal,
            (SYMBOL_A, gamma, reference),
        )
    return Section(
        "Activities",
        "Rates and equilibrium conditions are written in activities: concentrations referred "
        "to a standard and corrected by an activity coefficient. A solute is referred to "
        "1 mol/L, the Henry convention, and a solvent to its pure concentration, the Raoult "
        "convention, so pure water has unit activity.",
        (liquid,
         r"c^{\circ}_i = \begin{cases} 1000\ \mathrm{mol\,m^{-3}} & \text{solute} \\ "
         r"\rho_i / M_i & \text{solvent} \end{cases}") + ideal,
        (SYMBOL_A, gamma, reference,
         Symbol(r"\rho_i", "density of solvent $i$", r"\mathrm{kg\,m^{-3}}", "Solvent:density"),
         Symbol("M_i", "molar mass of solvent $i$", r"\mathrm{kg\,mol^{-1}}", "Solvent:molar_mass")),
    )


def _activity_coefficients(o: Options) -> Section:
    model = o.activity_model
    column = o.column
    cls = {"debye_huckel": "ActivityCoefficientDebyeHuckel", "davies": "ActivityCoefficientDavies",
           "sit": "ActivityCoefficientSIT"}[model]
    a_dh = Symbol(r"A_{\mathrm{DH}}", "Debye-Hückel coefficient", r"\mathrm{L^{1/2}\,mol^{-1/2}}",
                  f"{cls}:A", "THERMO_DH_A" if column else "")
    charge = Symbol("z_i", "charge number of species $i$", "", "Component:charge",
                    "THERMO_CHARGE" if column else "")
    reduced = Symbol(r"\tilde{I}", "ionic strength in mol/L", r"\mathrm{mol\,L^{-1}}")
    scaled = r"\tilde{I} = \frac{I}{1000\ \mathrm{mol\,m^{-3}}}"
    if model == "debye_huckel":
        return Section(
            "Activity coefficients: extended Debye-Hückel",
            "Valid to an ionic strength of about 0.1 mol/L.",
            (r"\log_{10}\gamma_i = -A_{\mathrm{DH}}\, z_i^2\, "
             r"\frac{\sqrt{\tilde{I}}}{1 + B\,\mathring{a}\,\sqrt{\tilde{I}}}", scaled),
            (a_dh,
             Symbol("B", "Debye-Hückel coefficient", r"\mathrm{m^{-1}}", f"{cls}:B",
                    "THERMO_DH_B" if column else ""),
             Symbol(r"\mathring{a}", "effective ion diameter", r"\mathrm{m}", f"{cls}:a_ion",
                    "THERMO_DH_A_ION" if column else ""),
             charge, reduced),
        )
    if model == "davies":
        return Section(
            "Activity coefficients: Davies",
            "Valid to an ionic strength of about 0.5 mol/L.",
            (r"\log_{10}\gamma_i = -A_{\mathrm{DH}}\, z_i^2 \left(\frac{\sqrt{\tilde{I}}}"
             r"{1 + \sqrt{\tilde{I}}} - 0.3\,\tilde{I}\right)", scaled),
            (a_dh, charge, reduced),
        )
    return Section(
        "Activity coefficients: specific ion interaction theory (SIT)",
        "Valid to an ionic strength of about 3.5 mol/L. A Debye-Hückel term with "
        "$B\\mathring{a} = 1.5$ and a sum of interactions with the ions of opposite charge. "
        "The sum runs over the species of the model, so the ions of a salt medium count only "
        "as species of it; a background ionic strength enters $D$ alone.",
        (r"\log_{10}\gamma_i = -z_i^2\, D + \sum_{k} \varepsilon(i,k)\, m_k, \qquad "
         r"D = \frac{A_{\mathrm{DH}}\,\sqrt{\tilde{I}}}{1 + B\mathring{a}\,\sqrt{\tilde{I}}}",
         r"m_k = \frac{c_k}{1000\ \mathrm{mol\,m^{-3}}}\ \mathrm{mol\,kg^{-1}}, \qquad " + scaled),
        (a_dh,
         Symbol(r"\varepsilon(i,k)", "interaction coefficient of species $i$ and $k$",
                r"\mathrm{kg\,mol^{-1}}", f"{cls}:epsilon", "THERMO_SIT_EPSILON" if column else ""),
         Symbol(r"B\mathring{a}", "Debye-Hückel term's $B$ times ion size",
                r"\mathrm{kg^{1/2}\,mol^{-1/2}}", f"{cls}:Ba", "THERMO_SIT_BA" if column else ""),
         Symbol("m_k", "molality of species $k$, from its concentration", r"\mathrm{mol\,kg^{-1}}"),
         charge, reduced),
        "Concentrations stand in for molalities: molality is the higher by 2 % in 1 mol/L NaCl "
        "and by 6 % in 3 mol/L. `common.SIT_EPSILON` has the values for the ions of the common "
        "buffers with Na+, K+ and Cl-.",
    )


def _permittivity(o: Options) -> Section:
    model = o.activity_model
    cls = {"debye_huckel": "ActivityCoefficientDebyeHuckel", "davies": "ActivityCoefficientDavies",
           "sit": "ActivityCoefficientSIT"}[model]
    ratio = r"\left(\frac{\varepsilon_{r,25}\cdot 298.15\ \mathrm{K}}{\varepsilon_r(T)\,T}\right)"
    if not o.permittivity:
        equations = [r"A_{\mathrm{DH}} = 0.509\ \mathrm{L^{1/2}\,mol^{-1/2}}"]
        if model == "debye_huckel":
            equations.append(r"B = 3.28 \times 10^{9}\ \mathrm{m^{-1}}")
        return Section(
            "Temperature and the solvent",
            "Without a permittivity the coefficients keep their values for water at "
            "$25\\,{}^{\\circ}\\mathrm{C}$ at every temperature, and the model warns when it runs "
            "more than 5 K away from that.",
            tuple(equations),
        )
    equations = [r"A_{\mathrm{DH}}(T) = A_{\mathrm{DH},25}\," + ratio + r"^{3/2}"]
    if model == "debye_huckel":
        equations.append(r"B(T) = B_{25}\," + ratio + r"^{1/2}")
    equations.append(r"\varepsilon_r(T) = 87.740 - 0.40008\,\vartheta + 9.398 \times 10^{-4}\,"
                     r"\vartheta^2 - 1.410 \times 10^{-6}\,\vartheta^3, \qquad "
                     r"\vartheta = T/\mathrm{K} - 273.15")
    source = ("A model with no `epsilon_r` of its own takes the permittivity of the model's "
              "single solvent, as `common.water` carries it." if not o.column else
              "A column model has no solvent species, so the permittivity is given to the "
              "activity model as `epsilon_r`, and the bridge writes the coefficients at the "
              "temperature of each section.")
    kept = (" $B\\mathring{a}$ and $\\varepsilon(i,k)$ keep their values at "
            "$25\\,{}^{\\circ}\\mathrm{C}$." if model == "sit" else "")
    return Section(
        "Temperature and the solvent",
        "The coefficients follow the relative permittivity $\\varepsilon_r$ of the solvent, "
        "here water's. " + source + kept,
        tuple(equations),
        (Symbol(r"\varepsilon_r", "relative permittivity of the solvent", "",
                f"{cls}:epsilon_r" if o.column else "Solvent:relative_permittivity"),
         Symbol(r"\varepsilon_{r,25}", "relative permittivity of water at 25 °C, 78.30"),
         Symbol(r"\vartheta", "temperature in degrees Celsius")),
        "$A_{\\mathrm{DH},25} = 0.509$ is the default `A`, which belongs to water at "
        "$25\\,{}^{\\circ}\\mathrm{C}$, so results at that temperature are unchanged.",
    )


def _ionic_strength(o: Options) -> Section:
    symbols = [Symbol("I", "ionic strength", U_C, "ReactionModel:ionic_strength")]
    if o.ionic_strength_model == "ideal":
        equations = (r"I = \frac{1}{2} \sum_{i} z_i^2\, c_i",)
        text = "From the charges of the species."
    elif o.ionic_strength_model == "background":
        equations = (r"I = I_{\mathrm{bg}} + \frac{1}{2} \sum_{i} z_i^2\, c_i",)
        text = ("From the charges of the species, on top of a background for the ions the "
                "model does not track.")
        symbols.append(Symbol(r"I_{\mathrm{bg}}", "background ionic strength", U_C,
                              "IonicStrengthBackground:I_bg",
                              "THERMO_IONIC_STRENGTH_BG" if o.column else ""))
    else:
        equations = (r"I = I_{\mathrm{fix}}",)
        text = "Held at a set value, whatever the composition."
        symbols.append(Symbol(r"I_{\mathrm{fix}}", "fixed ionic strength", U_C, "IonicStrengthFixed:I"))
    after = ("The solver always adds the composition to `THERMO_IONIC_STRENGTH_BG`, so a "
             "column takes no fixed ionic strength." if o.column else "")
    return Section("Ionic strength", text, equations, tuple(symbols), after)


def _equilibrium_constant(o: Options) -> Section:
    form = o.equilibrium_constant
    enthalpy = Symbol(r"\Delta_{\mathrm{r}} H^{\circ}_j", "standard reaction enthalpy", U_H)
    entropy = Symbol(r"\Delta_{\mathrm{r}} S^{\circ}_j", "standard reaction entropy", U_S)
    reference = Symbol(r"T_{\mathrm{ref}}", "reference temperature", U_K)
    pka = Symbol(r"\mathrm{p}K_{a,j}", "pKa at the reference temperature", "", "pKa:value")
    if form == "fixed":
        return Section(
            "Equilibrium constant",
            "The same at every temperature: `EquilibriumConstant(K_eq)`, or `pKa(value)` for "
            "an acid.",
            (r"K_j(T) = K_j", r"K_j = 10^{-\mathrm{p}K_{a,j}}"),
            (replace(SYMBOL_K, python="EquilibriumConstant:K_eq"), pka),
        )
    if form == "vant_hoff":
        cls = "EquilibriumConstantVantHoff"
        return Section(
            "Equilibrium constant: van't Hoff",
            "A constant reaction enthalpy and entropy. `pKa(value, dH)` builds the same from a "
            "pKa at $T_{\\mathrm{ref}}$, with "
            "$\\Delta_{\\mathrm{r}} S^{\\circ}_j = \\Delta_{\\mathrm{r}} H^{\\circ}_j / T_{\\mathrm{ref}}"
            " - R \\ln 10\\;\\mathrm{p}K_{a,j}$.",
            (r"\ln K_j(T) = -\frac{\Delta_{\mathrm{r}} H^{\circ}_j}{R\,T} + "
             r"\frac{\Delta_{\mathrm{r}} S^{\circ}_j}{R}",
             r"\ln K_j(T) = -\ln 10\;\mathrm{p}K_{a,j} - \frac{\Delta_{\mathrm{r}} H^{\circ}_j}{R}"
             r"\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)"),
            (replace(enthalpy, python=f"{cls}:dH"), replace(entropy, python=f"{cls}:dS"),
             replace(reference, python="pKa:T_ref"), pka, SYMBOL_R),
        )
    if form == "vant_hoff_cp":
        cls = "EquilibriumConstantVantHoffCp"
        return Section(
            "Equilibrium constant: van't Hoff with heat capacity",
            "Kirchhoff's correction: the reaction enthalpy and entropy change with temperature "
            "at the reaction heat capacity. `pKa(value, dH, dCp=...)` builds the same from a pKa "
            "at $T_{\\mathrm{ref}}$, as `common` does for its buffers.",
            (r"\Delta_{\mathrm{r}} H^{\circ}_j(T) = \Delta_{\mathrm{r}} H^{\circ}_{j} + "
             r"\Delta_{\mathrm{r}} C^{\circ}_{p,j}\,(T - T_{\mathrm{ref}}), \qquad "
             r"\Delta_{\mathrm{r}} S^{\circ}_j(T) = \Delta_{\mathrm{r}} S^{\circ}_{j} + "
             r"\Delta_{\mathrm{r}} C^{\circ}_{p,j} \ln\frac{T}{T_{\mathrm{ref}}}",
             r"\ln K_j(T) = -\frac{\Delta_{\mathrm{r}} H^{\circ}_j(T)}{R\,T} + "
             r"\frac{\Delta_{\mathrm{r}} S^{\circ}_j(T)}{R}"),
            (replace(enthalpy, meaning="standard reaction enthalpy at $T_{\\mathrm{ref}}$",
                     python=f"{cls}:dH"),
             replace(entropy, meaning="standard reaction entropy at $T_{\\mathrm{ref}}$",
                     python=f"{cls}:dS"),
             Symbol(r"\Delta_{\mathrm{r}} C^{\circ}_{p,j}", "standard reaction heat capacity", U_S,
                    f"{cls}:dCp"),
             replace(reference, python=f"{cls}:T_ref"), SYMBOL_R),
        )
    if form == "polynomial":
        return Section(
            "Equilibrium constant: polynomial",
            "The logarithm of the constant as a polynomial in temperature, coefficients in "
            "ascending order.",
            (r"\ln K_j(T) = \sum_{k=0}^{n} \alpha_k\, T^k",),
            (Symbol(r"\alpha_k", "coefficient of $T^k$", r"\mathrm{K^{-k}}",
                    "EquilibriumConstantPolynomial:coeffs"),),
        )
    return Section(
        "Equilibrium constant: tabulated",
        "Interpolated linearly between tabulated values; outside the table it stays at the "
        "values at its ends.",
        (r"K_j(T) = K_n + \frac{K_{n+1} - K_n}{T_{n+1} - T_n}\,(T - T_n), \qquad "
         r"T_n \le T \le T_{n+1}",),
        (Symbol("T_n", "tabulated temperatures, increasing", U_K, "EquilibriumConstantTabulated:T_data"),
         Symbol("K_n", "tabulated equilibrium constants", "", "EquilibriumConstantTabulated:K_data")),
    )


def _rate_constant(o: Options) -> Section:
    form = o.rate_constant
    both = o.reaction == "mass_action"
    title = "Rate constants" if both else "Rate constant"
    unit = ("Both are in concentration units, and $k_{r,j}$ takes the same forms as $k_{f,j}$, "
            "independently of it." if both else
            "$k_{f,j}$ is in $\\mathrm{mol\\,m^{-3}\\,s^{-1}}$, since activities have no unit.")
    if form == "fixed":
        return Section(title, "The same at every temperature. " + unit,
                       (r"k_{f,j}(T) = k_{f,j}",),
                       (Symbol(r"k_{f,j}", "forward rate constant", "", "RateConstantFixed:kf_value"),))
    if form == "arrhenius":
        return Section(
            f"{title}: Arrhenius",
            "An activation energy. " + unit,
            (r"k_{f,j}(T) = A_j \exp\left(-\frac{E_{a,j}}{R\,T}\right)",),
            (Symbol("A_j", "pre-exponential factor, in the unit of $k_{f,j}$", "",
                    "RateConstantArrhenius:A"),
             Symbol(r"E_{a,j}", "activation energy", U_H, "RateConstantArrhenius:Ea"), SYMBOL_R),
        )
    if form == "polynomial":
        return Section(
            f"{title}: polynomial",
            "The logarithm of the constant as a polynomial in temperature, coefficients in "
            "ascending order. " + unit,
            (r"\ln k_{f,j}(T) = \sum_{k=0}^{n} b_k\, T^k",),
            (Symbol("b_k", "coefficient of $T^k$", r"\mathrm{K^{-k}}", "RateConstantPolynomial:coeffs"),),
        )
    return Section(
        f"{title}: tabulated",
        "Interpolated linearly between tabulated values; outside the table it stays at the "
        "values at its ends. " + unit,
        (r"k_{f,j}(T) = k_n + \frac{k_{n+1} - k_n}{T_{n+1} - T_n}\,(T - T_n), \qquad "
         r"T_n \le T \le T_{n+1}",),
        (Symbol("T_n", "tabulated temperatures, increasing", U_K, "RateConstantTabulated:T_data"),
         Symbol("k_n", "tabulated rate constants", "", "RateConstantTabulated:kf_data")),
    )


def _state_of_rest(o: Options) -> Section:
    totals = r"L\,\mathbf{c} = L\,\mathbf{c}^{0}"
    start = Symbol(r"\mathbf{c}^{0}", "composition at the start", U_C, "solve_equilibrium:c0")
    text = ("`solve_equilibrium` finds the composition at which every net rate vanishes, by "
            "Newton's method on $\\ln c$, keeping the totals the reactions conserve.")
    if o.reaction == "thermodynamic":
        return Section(
            "State of rest",
            text + (" A kinetic reaction comes to rest where its forward and backward rates "
                    "balance, which is its equilibrium." if o.kinetic else ""),
            (r"\ln Q_j(\mathbf{a}) = \ln K_j(T), \quad j = 1, \dots, M, \qquad " + totals,),
            (start, SYMBOL_L),
        )
    return Section(
        "State of rest",
        text + " A reaction that runs one way has none.",
        (r"\sum_{i} \bigl(e^{\mathrm{b}}_{ij} - e^{\mathrm{f}}_{ij}\bigr) \ln c_i = "
         r"\ln\frac{k_{f,j}(T)}{k_{r,j}(T)}, \qquad " + totals,),
        (start, SYMBOL_L),
    )


def sections(options: Options) -> list[Section]:
    """The equations of a setup, from the balances down to the constants in them."""
    o = normalise(options)
    found = [_column_balances(o) if o.column else _batch_balances(o)]
    if o.column:
        found.append(_column_temperature(o))
    if o.setting == "energy_balance":
        found.append(_energy_balance(o))
    found.append(_rate_law(o))
    if o.uses_activities or o.setting in ("bound", "cross_phase"):
        found.append(_activities(o))
    if o.activity_model != "ideal":
        found += [_activity_coefficients(o), _permittivity(o), _ionic_strength(o)]
    if o.has_equilibrium_constant:
        found.append(_equilibrium_constant(o))
    if o.has_rate_constant:
        found.append(_rate_constant(o))
    if not o.column and o.reaction != "enzymatic":
        found.append(_state_of_rest(o))
    return found


def symbols(options: Options) -> list[Symbol]:
    """The symbols of a setup's equations, each once, in the order they first appear."""
    seen: dict[str, Symbol] = {}
    for section in sections(options):
        for symbol in section.symbols:
            seen.setdefault(symbol.tex, symbol)
    return list(seen.values())


def python_name(reference: str) -> str:
    """How a symbol's Python reference reads: Name(argument=…) or a dotted name."""
    if ":" in reference:
        name, argument = reference.split(":")
        return f"{name}({argument}=…)"
    return reference


def symbol_table(options: Options) -> str:
    """The symbols as a Markdown table, with the solver fields in a column setting."""
    o = normalise(options)
    head = ["Symbol", "Meaning", "Unit", "Python"] + (["Solver field"] if o.column else [])
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for symbol in symbols(o):
        cells = [f"${symbol.tex}$", symbol.meaning, f"${symbol.unit}$" if symbol.unit else "–",
                 f"`{python_name(symbol.python)}`" if symbol.python else ""]
        if o.column:
            cells.append(", ".join(f"`{name}`" for name in symbol.field.split(", ") if name))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


_WHERE = {
    "batch": "in a batch at a set temperature",
    "energy_balance": "in a batch with an energy balance",
    "liquid": "in the liquid of a column",
    "bound": "among the bound states of a column's particles",
    "cross_phase": "between the liquid and the bound states of a column's particles",
}
_K_FORMS = {
    "fixed": "a fixed K",
    "vant_hoff": "K(T) by van't Hoff",
    "vant_hoff_cp": "K(T) by van't Hoff with a heat capacity",
    "polynomial": "ln K(T) a polynomial in T",
    "tabulated": "K(T) from a table",
}
# For k_f alone, and for the k_f and k_r of mass action
_RATE_FORMS = {
    "fixed": ("a fixed k_f", "fixed k_f and k_r"),
    "arrhenius": ("k_f(T) by Arrhenius", "k_f(T) and k_r(T) by Arrhenius"),
    "polynomial": ("ln k_f(T) a polynomial in T", "ln k_f(T) and ln k_r(T) polynomials in T"),
    "tabulated": ("k_f(T) from a table", "k_f(T) and k_r(T) from tables"),
}
_ACTIVITY_PHRASES = {
    "debye_huckel": "extended Debye-Hückel activity coefficients",
    "davies": "Davies activity coefficients",
    "sit": "SIT activity coefficients",
}
_IONIC_PHRASES = {
    "ideal": "the ionic strength from the composition",
    "background": "the ionic strength from the composition plus a background",
    "fixed": "a fixed ionic strength",
}


def _and(phrases: list[str]) -> str:
    return phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + " and " + phrases[-1]


def summary(options: Options) -> str:
    """One sentence that names the setup."""
    o = normalise(options)
    if o.reaction == "thermodynamic":
        head = f"A ThermodynamicReaction in {MODES[o.mode].lower()} mode"
    elif o.reaction == "mass_action":
        head = "A MassActionReaction"
    else:
        head = f"An EnzymaticReaction with a {RATE_LAWS[o.rate_law]} rate law"
        head += " that depends on pH" if o.ph_dependent else ""
    head += " " + _WHERE[o.setting]
    if o.programme:
        head = head.replace("at a set temperature", "following a temperature programme")
    if o.heat_exchange:
        head += " that exchanges heat with its surroundings"
    if o.sections:
        head += ", a temperature for each section"
    details = []
    if o.has_equilibrium_constant:
        details.append(_K_FORMS[o.equilibrium_constant])
    if o.has_rate_constant:
        details.append(_RATE_FORMS[o.rate_constant][o.reaction == "mass_action"])
    if o.activity_model != "ideal":
        details.append(_ACTIVITY_PHRASES[o.activity_model]
                       + (" that follow the permittivity of water" if o.permittivity
                          else " at their 25 °C values"))
        details.append(_IONIC_PHRASES[o.ionic_strength_model])
    elif o.uses_activities or o.setting in ("bound", "cross_phase"):
        details.append("ideal activities")
    return head + (", with " + _and(details) if details else "") + "."


def assumptions(options: Options) -> list[str]:
    """What the equations of a setup take for granted."""
    o = normalise(options)
    found = ["Concentrations are in mol/m³ throughout."]
    if o.column:
        found.append("The solver carries transport and has no energy balance: the temperature "
                     "is a setting, and $K$ and $k_f$ are evaluated at it before the run.")
    else:
        found.append("The batch is well mixed and keeps its volume.")
    if o.setting == "energy_balance":
        found.append("The solvents give the heat capacity, and dilute solutes add none to it.")
    if o.reaction == "thermodynamic" and o.kinetic:
        found.append("Detailed balance holds by construction, since $k_r = k_f/K$.")
    if o.reaction == "mass_action":
        found.append("Nothing ties $k_f/k_r$ to an equilibrium constant.")
    if o.reaction == "enzymatic":
        found.append("The rate law is in concentrations and does not run backwards.")
    if o.setting in ("bound", "cross_phase"):
        found.append("Bound states have ideal activities and no charge, and take no part in "
                     "the ionic strength, which is that of the liquid.")
    if o.column and not o.kinetic:
        found.append("Rapid equilibrium works in the liquid only.")
    limit = {"debye_huckel": "0.1", "davies": "0.5", "sit": "3.5"}.get(o.activity_model)
    if limit:
        found.append(f"The activity model holds to an ionic strength of about {limit} mol/L.")
    if o.activity_model == "sit":
        found.append("Concentrations stand in for molalities.")
    return found


REFERENCES = {
    "debye_huckel": "P. Debye and E. Hückel, Zur Theorie der Elektrolyte, "
                    "Physikalische Zeitschrift 24, 185 (1923).",
    "davies": "C. W. Davies, Ion Association, Butterworths, London (1962).",
    "sit": "I. Grenthe, F. Mompean, K. Spahiu and H. Wanner, Guidelines for the extrapolation "
           "to zero ionic strength, TDB-2, OECD Nuclear Energy Agency (2013).",
    "permittivity": "C. G. Malmberg and A. A. Maryott, Dielectric constant of water from "
                    "0 to 100 °C, Journal of Research of the National Bureau of Standards 56, 1 "
                    "(1956).",
    "michaelis_menten": "L. Michaelis and M. L. Menten, Die Kinetik der Invertinwirkung, "
                        "Biochemische Zeitschrift 49, 333 (1913).",
    "hill": "A. V. Hill, The possible effects of the aggregation of the molecules of "
            "haemoglobin on its dissociation curves, Journal of Physiology 40, iv (1910).",
}


def references(options: Options) -> list[str]:
    """The sources of the models in a setup's equations."""
    o = normalise(options)
    keys = []
    if o.activity_model != "ideal":
        keys.append(o.activity_model)
        if o.permittivity:
            keys.append("permittivity")
    if o.reaction == "enzymatic":
        keys.append(o.rate_law)
    return [REFERENCES[key] for key in keys]


# ── the LaTeX download ───────────────────────────────────────────────────────

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                "$": r"\$"}


def _tex_escape(text: str) -> str:
    return "".join(_TEX_SPECIAL.get(char, char) for char in text)


def _tex_code(text: str) -> str:
    """Code in typewriter type, which may break after a bracket or a dot."""
    return r"\texttt{" + re.sub(r"([(.])", r"\1\\allowbreak{}", _tex_escape(text)) + "}"


def _tex_text(markdown: str) -> str:
    """Text with `code` and $math$ as LaTeX: code in typewriter type, math left as it is."""
    out = []
    for n, part in enumerate(markdown.split("`")):
        if n % 2:
            out.append(r"\texttt{" + _tex_escape(part) + "}")
            continue
        for m, piece in enumerate(part.split("$")):
            out.append("$" + piece + "$" if m % 2 else _tex_escape(piece))
    return "".join(out)


def latex_document(options: Options) -> str:
    """The equations of a setup as a LaTeX document of its own."""
    o = normalise(options)
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{array,longtable,booktabs}",
        r"\usepackage[margin=2.5cm]{geometry}",
        r"\usepackage{parskip}",
        r"\title{Model equations}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        "",
        _tex_text(summary(o)),
        "",
    ]
    for section in sections(o):
        lines += [r"\section*{" + _tex_escape(section.title) + "}", ""]
        if section.text:
            lines += [_tex_text(section.text), ""]
        for equation in section.equations:
            lines += [r"\begin{equation*}", equation, r"\end{equation*}"]
        if section.after:
            lines += ["", _tex_text(section.after)]
        lines.append("")
    # The meanings and the Python names wrap, so that the table fits between the margins
    lines += [r"\section*{Symbols}", r"\begingroup\small",
              r"\begin{longtable}{@{}l >{\raggedright\arraybackslash}p{5.0cm} l "
              r">{\raggedright\arraybackslash}p{5.8cm}@{}}",
              r"\toprule", r"Symbol & Meaning & Unit & Python \\", r"\midrule", r"\endhead"]
    for symbol in symbols(o):
        unit = f"${symbol.unit}$" if symbol.unit else "--"
        python = _tex_code(python_name(symbol.python)) if symbol.python else ""
        lines.append(f"${symbol.tex}$ & {_tex_text(symbol.meaning)} & {unit} & {python} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
    found = references(o)
    if found:
        lines += [r"\section*{References}", r"\begin{enumerate}"]
        lines += [r"\item " + _tex_text(text) for text in found]
        lines += [r"\end{enumerate}", ""]
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


# ── the Python download ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Example:
    """The reaction a script builds, with its constants at T_REF."""

    equation: str
    K: float          # equilibrium constant at T_REF
    K_code: str       # the same as the script writes it
    dH: float         # J/mol
    dCp: float        # J/(mol K)
    kf: float         # forward rate constant at T_REF, mol/(m3 s), of the activity form
    Ea: float         # J/mol

    def ln_K(self, T: float) -> float:
        """ln K(T) by van't Hoff with heat capacity, which the other forms are fitted to."""
        dH = self.dH + self.dCp * (T - T_REF)
        dS = self.dH / T_REF + R * math.log(self.K) + self.dCp * math.log(T / T_REF)
        return -dH / (R * T) + dS / R

    def k_f(self, T: float) -> float:
        """k_f(T) by Arrhenius, which the other forms are fitted to."""
        return self.kf * math.exp(-self.Ea / R * (1.0 / T - 1.0 / T_REF))


# Acetic acid, with the pKa, enthalpy and heat capacity reactions.common has for it
ACID = _Example("HAc <-> Ac- + H+", 10**-4.756, "10**-4.756", -0.41e3, -142.0, 50.0, 40e3)
# Two bound states of a particle, such as two conformations of an adsorbed protein
SITES = _Example("B1 <-> B2", 2.5, "2.5", -10e3, -50.0, 50.0, 40e3)
# Calcium taking the place of sodium on an ion exchanger
EXCHANGE = _Example("Ca2+ + 2 RNa <-> R2Ca + 2 Na+", 4.0, "4.0", -5e3, -20.0, 1e3, 40e3)

FIT_TEMPERATURES = np.linspace(278.15, 338.15, 13)              # 5 to 65 °C
TABLE_TEMPERATURES = [278.15, 288.15, 298.15, 308.15, 318.15, 328.15]
SECTION_TEMPERATURES = [288.15, 308.15]
C_STANDARD = 1000.0    # mol/m3


def _num(value: float, digits: int = 6) -> str:
    text = f"{value:.{digits}g}"
    return text if any(c in text for c in ".en") else text + ".0"


def _example(o: Options) -> _Example:
    return {"bound": SITES, "cross_phase": EXCHANGE}.get(o.setting, ACID)


def _polynomial(values) -> list[str]:
    """Coefficients of a quadratic in T through values at FIT_TEMPERATURES, in ascending order."""
    return [_num(c, 10) for c in np.polyfit(FIT_TEMPERATURES, values, 2)[::-1]]


def _equilibrium_constant_code(o: Options, ex: _Example) -> list[str]:
    form = o.equilibrium_constant
    if form == "fixed":
        line = f"K = rx.EquilibriumConstant({ex.K_code})"
        return [line + ("  # or rx.pKa(4.756)" if ex is ACID else "")]
    if form in ("vant_hoff", "vant_hoff_cp"):
        lines = [f"dH = {_num(ex.dH)}  # J/mol, reaction enthalpy at T_REF",
                 f"dS = dH / T_REF + R * math.log({ex.K_code})  # J/(mol K), so that K(T_REF) = {ex.K_code}"]
        if form == "vant_hoff":
            same = ["# rx.pKa(4.756, dH=dH) builds the same"] if ex is ACID else []
            return lines + same + ["K = rx.EquilibriumConstantVantHoff(dH=dH, dS=dS, T_ref=T_REF)"]
        return lines + [f"dCp = {_num(ex.dCp)}  # J/(mol K), reaction heat capacity",
                        "K = rx.EquilibriumConstantVantHoffCp(dH=dH, dS=dS, dCp=dCp, T_ref=T_REF)"]
    if form == "polynomial":
        coefficients = _polynomial([ex.ln_K(T) for T in FIT_TEMPERATURES])
        return ["# ln K = a0 + a1 T + a2 T^2, fitted from 5 to 65 °C",
                f"K = rx.EquilibriumConstantPolynomial([{', '.join(coefficients)}])"]
    values = [_num(math.exp(ex.ln_K(T)), 5) for T in TABLE_TEMPERATURES]
    return ["K = rx.EquilibriumConstantTabulated(",
            f"    T_data=[{', '.join(_num(T) for T in TABLE_TEMPERATURES)}],",
            f"    K_data=[{', '.join(values)}],",
            ")"]


def _rate_constant_code(o: Options, name: str, k, Ea: float, unit: str) -> list[str]:
    """The script lines that make rate constant `name`, which is k(T) at every temperature."""
    form = o.rate_constant
    if form == "fixed":
        return [f"{name} = rx.RateConstantFixed({_num(k(T_REF))})  # {unit}"]
    if form == "arrhenius":
        A = k(T_REF) * math.exp(Ea / (R * T_REF))
        return [f"{name} = rx.RateConstantArrhenius(A={_num(A)}, Ea={_num(Ea)})"
                f"  # {unit} at 25 °C: {_num(k(T_REF), 4)}"]
    if form == "polynomial":
        coefficients = _polynomial([math.log(k(T)) for T in FIT_TEMPERATURES])
        return [f"# ln {name} = b0 + b1 T + b2 T^2 in {unit}, fitted from 5 to 65 °C",
                f"{name} = rx.RateConstantPolynomial([{', '.join(coefficients)}])"]
    return [f"{name} = rx.RateConstantTabulated(  # {unit}",
            f"    T_data=[{', '.join(_num(T) for T in TABLE_TEMPERATURES)}],",
            f"    kf_data=[{', '.join(_num(k(T), 5) for T in TABLE_TEMPERATURES)}],",
            ")"]


def _activity_code(o: Options) -> list[str]:
    model = o.activity_model
    argument = "epsilon_r=water_relative_permittivity" if o.column and o.permittivity else ""
    if model == "ideal":
        made = "rx.ActivityCoefficientIdeal()"
    elif model == "debye_huckel":
        made = f"rx.ActivityCoefficientDebyeHuckel({argument})"
    elif model == "davies":
        made = f"rx.ActivityCoefficientDavies({argument})"
    else:
        made = "rx.ActivityCoefficientSIT(common.SIT_EPSILON" + (f", {argument})" if argument else ")")
    ionic = {
        None: "rx.IonicStrengthIdeal()",
        "ideal": "rx.IonicStrengthIdeal()",
        "background": "rx.IonicStrengthBackground(I_bg=50.0)  # mol/m³",
        "fixed": "rx.IonicStrengthFixed(I=150.0)  # mol/m³",
    }[o.ionic_strength_model]
    return [f"activity = {made}", f"ionic_strength = {ionic}"]


def _water_code(o: Options) -> list[str]:
    if o.activity_model != "ideal" and not o.permittivity:
        return ["# Water without a permittivity, so the activity model keeps its 25 °C coefficients",
                'water = rx.Component("water", species=[rx.Solvent("H2O", heat_capacity=75.33)])']
    if o.activity_model != "ideal":
        return ["water = common.water  # its permittivity sets the activity coefficients' temperature"]
    return ["water = common.water"]


def _reaction_code(o: Options, ex: _Example) -> list[str]:
    if o.reaction == "enzymatic":
        law = ('rx.MichaelisMenten(Vmax=0.5, Km=2.0, substrate="S")' if o.rate_law == "michaelis_menten"
               else 'rx.HillRate(Vmax=0.5, Km=2.0, n=2.0, substrate="S")')
        lines = [f"rate = {law}  # Vmax in mol/(m³ s), Km in mol/m³"]
        if o.ph_dependent:
            lines.append("rate = rx.ModulatedRate(rate, rx.BellModulator(pKa1=5.5, pKa2=8.5))")
        enthalpy = ", enthalpy=-20e3" if o.setting == "energy_balance" else ""
        return lines + [f'reaction = rx.EnzymaticReaction("S -> P", rate{enthalpy})'
                        + ("  # J/mol" if enthalpy else "")]
    if o.reaction == "mass_action":
        lines = ["# Mass action in concentrations: kf = k_f / c° and kr = kf / (K c°) at T_REF"]
        lines += _rate_constant_code(o, "kf", lambda T: ex.k_f(T) / C_STANDARD, ex.Ea, "1/s")
        lines += _rate_constant_code(o, "kr",
                                     lambda T: ex.k_f(T) / C_STANDARD / (math.exp(ex.ln_K(T)) * C_STANDARD),
                                     ex.Ea - ex.dH, "m³/(mol s)")
        enthalpy = (", enthalpy=dH" if o.setting == "energy_balance" and o.rate_constant == "fixed"
                    else "")
        if enthalpy:
            lines.append(f"dH = {_num(ex.dH)}  # J/mol: fixed constants carry no enthalpy")
        return lines + [f'reaction = rx.MassActionReaction("{ex.equation}", kf=kf, kr=kr{enthalpy})']
    lines = _equilibrium_constant_code(o, ex)
    if o.kinetic:
        lines += _rate_constant_code(o, "kf", ex.k_f, ex.Ea, "mol/(m³ s)")
        return lines + [f'reaction = rx.ThermodynamicReaction("{ex.equation}", mode="kinetic",',
                        "                                  equilibrium_constant=K, rate_constant=kf)"]
    return lines + [f'reaction = rx.ThermodynamicReaction("{ex.equation}", mode="equil",',
                    "                                  equilibrium_constant=K)"]


def _model_code(o: Options) -> list[str]:
    activities = o.uses_activities and o.setting != "bound"
    arguments = ["    reactions=[reaction],"]
    if activities:
        arguments += ["    activity_coefficient=activity,", "    ionic_strength=ionic_strength,"]
    salt = ['rx.Component("Na+", charge=+1)', 'rx.Component("Cl-", charge=-1)']
    if o.setting == "bound":
        components = ['rx.Component("B1")', 'rx.Component("B2")']
    elif o.setting == "cross_phase":
        components = ['rx.Component("Na+", charge=+1)', 'rx.Component("Ca2+", charge=+2)',
                      'rx.Component("Cl-", charge=-1)', 'rx.Component("RNa")', 'rx.Component("R2Ca")']
    elif o.setting == "liquid":
        components = ["common.H_plus", "common.acetic_acid"] + salt
    elif o.reaction == "enzymatic":
        components = ["water", "common.H_plus", 'rx.Component("S")', 'rx.Component("P")'] + salt
    else:
        components = ["water", "common.H_plus", "common.acetic_acid"] + salt
    return (["model = rx.ReactionModel("]
            + _wrap("    components=[", components, "],") + arguments + [")"])


def _wrap(prefix: str, items: list[str], suffix: str, width: int = 88) -> list[str]:
    """prefix, the items separated by commas and suffix, over as many lines as width needs."""
    lines, line = [], prefix
    for n, item in enumerate(items):
        piece = item + (suffix if n == len(items) - 1 else ",")
        if line != prefix and len(line) + 1 + len(piece) > width:
            lines.append(line)
            line = " " * len(prefix) + piece
        else:
            line += ("" if line == prefix else " ") + piece
    return lines + [line]


def _main_code(o: Options) -> list[str]:
    if o.column:
        bound = {"bound": ', bound=["B1", "B2"]',
                 "cross_phase": ', bound=["RNa", "R2Ca"], phase_ratio=3.0'}.get(o.setting, "")
        T = f"[{', '.join(_num(T) for T in SECTION_TEMPERATURES)}]" if o.sections else "T_REF"
        where = {
            "liquid": ['config["model"]["unit_001"]["NREAC_LIQUID"] = 1',
                       'config["model"]["unit_001"]["liquid_reaction_000"] = group'],
            "bound": ['particle = config["model"]["unit_001"]["particle_type_000"]',
                      'particle["NREAC_SOLID"] = 1', 'particle["solid_reaction_000"] = group'],
            "cross_phase": ['particle = config["model"]["unit_001"]["particle_type_000"]',
                            'particle["NREAC_CROSS_PHASE"] = 1',
                            'particle["cross_phase_reaction_000"] = group'],
        }[o.setting]
        return ([f"group = rx.to_simulator_reaction(model, T={T}{bound})",
                 "# Into a solver input, whose components follow model.species_names:"]
                + [f"#     {line}" for line in where]
                + ["", 'if __name__ == "__main__":',
                   "    print(model.species_names)",
                   "    print(json.dumps(group, indent=2))"])
    if o.reaction == "enzymatic":
        solutes = '{"S": 10.0, "P": 0.0, "H+": 1e-4, "Na+": 100.0, "Cl-": 100.0}'
        span, names = "(0.0, 60.0)", '("S", "P")'
        about = "10 mM substrate in 100 mM sodium chloride at pH 7"
    else:
        solutes = '{"HAc": 100.0, "Ac-": 0.0, "H+": 1e-4, "Na+": 100.0, "Cl-": 100.0}'
        span, names = "(0.0, 10.0)", '("HAc", "Ac-", "H+")'
        about = "100 mM acetic acid in 100 mM sodium chloride, starting at pH 7"
    lines = ['if __name__ == "__main__":',
             f"    # {about}.",
             "    # The solution holds the solvent at its pure concentration.",
             f"    solutes = {solutes}  # mol/m³",
             "    solution = rx.Solution(water, solutes=solutes)"]
    report = [f"    for name in {names}:",
              '        print(f"{name:>4} {result.y[model.species_index[name], -1]:.6g} mol/m³")']
    if o.setting == "energy_balance":
        exchange = ",\n                         heat_transfer=1e4, T_surroundings=T_REF" if o.heat_exchange else ""
        return lines + [
            f"    result = rx.simulate(model, solution.c0, t_span={span}, T=T_REF,",
            "                         prescribed=solution.prescribed,",
            f'                         solvent_composition={{"water": 1.0}}{exchange})',
        ] + report + ['    print(f"   T {result[\'T\'][-1]:.6f} K")']
    T = "lambda t: T_REF + 2.0 * t" if o.programme else "T_REF"
    if o.programme:
        lines.append("    # The temperature rises by 2 K a second, 20 K over the run")
    if o.kinetic:
        return lines + [
            f"    result = rx.simulate(model, solution.c0, t_span={span}, T={T},",
            "                         prescribed=solution.prescribed)",
        ] + report
    lines += [
        "    c = rx.solve_equilibrium(model, solution.c0, T=T_REF, prescribed=solution.prescribed)",
        f"    for name in {names}:",
        '        print(f"{name:>4} {c[name]:.6g} mol/m³")',
    ]
    if o.programme:
        lines += [
            f"    result = rx.simulate(model, solution.c0, t_span={span}, T={T},",
            "                         prescribed=solution.prescribed)",
            '    print("At the end of the programme:")',
        ] + report
    return lines


def python_script(options: Options) -> str:
    """A script that builds the model of a setup and runs it, or writes its solver input."""
    o = normalise(options)
    ex = _example(o)
    body = ["R = 8.314462618  # J/(mol K)", "T_REF = 298.15  # K", ""]
    if o.setting not in ("bound", "cross_phase", "liquid"):
        body += _water_code(o) + [""]
    body += _reaction_code(o, ex) + [""]
    if o.uses_activities and o.setting != "bound":
        body += _activity_code(o) + [""]
    body += _model_code(o) + [""]
    body += _main_code(o)
    text = "\n".join(body)
    imports = []
    if o.column:
        imports.append("import json")
    if "math." in text:
        imports.append("import math")
    imports += ["", "import reactions as rx"]
    if "common." in text:
        imports.append("from reactions import common")
    if "water_relative_permittivity" in text:
        imports.append("from reactions.activity import water_relative_permittivity")
    while imports and imports[0] == "":
        imports.pop(0)
    header = ['"""' + textwrap.fill(summary(o), 88, subsequent_indent=""), "",
              "Made by the model equations page of the thermodynamic-reactions documentation app.",
              '"""', ""]
    return "\n".join(header + imports + ["", ""] + body) + "\n"


# Standard output and the warning filters belong to the whole process, so the scripts
# of two visitors run one at a time.
_RUNNING = threading.Lock()


def run_script(script: str, main: bool = True) -> tuple[dict, str, list[str]]:
    """Run a script from python_script, as a program or only up to its model.

    Returns its namespace, what it printed and the warnings it gave, each once.
    """
    namespace = {"__name__": "__main__" if main else "reaction_model"}
    printed = io.StringIO()
    with _RUNNING, warnings.catch_warnings(record=True) as caught, \
            contextlib.redirect_stdout(printed):
        warnings.simplefilter("default")
        exec(compile(script, "reaction_model.py", "exec"), namespace)
    messages = [str(warning.message) for warning in caught
                if not issubclass(warning.category, (DeprecationWarning, PendingDeprecationWarning,
                                                     FutureWarning))]
    return namespace, printed.getvalue(), list(dict.fromkeys(messages))


def solver_fields(group: dict) -> set[str]:
    """The field names in a solver input group."""
    return {name for name in group if re.fullmatch(r"[A-Z_]+", name)}
