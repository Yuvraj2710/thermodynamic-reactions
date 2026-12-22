# Thermodynamic reactions for Chromatography

[![CI](https://github.com/Yuvraj2710/thermodynamic-reactions/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuvraj2710/thermodynamic-reactions/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Yuvraj2710/thermodynamic-reactions/graph/badge.svg)](https://codecov.io/gh/Yuvraj2710/thermodynamic-reactions)

Thermodynamically consistent reaction source terms for chromatography and reactor models,
with a compiled C++ reaction model that runs them inside a column simulation.

A reversible reaction has three rate parameters and only two degrees of freedom: the
equilibrium constant fixes the ratio `k_f / k_r`. Fitting `k_f` and `k_r` independently
lets a model drift away from detailed balance, and a model that can relax towards the
wrong equilibrium will do so somewhere in a parameter sweep. Here `K` is the parameter and
`k_r = k_f / K` is always derived, so consistency is structural rather than something a
calibration can break.

Between reactions it is checked instead. Where reactions close a cycle, as `A <-> B`,
`B <-> C` and `C <-> A` do, their equilibrium constants have to multiply to one, or no free
energy lies behind them and they turn around the cycle for ever. A reaction that combines
others, as the last of a cycle does, takes its `K` from theirs, and its enthalpy and heat
capacity too, which keeps the cycle closed as the temperature moves. `ReactionModel`
refuses a model whose values don't follow; mass-action reactions, with their independent
`k_f` and `k_r`, are left out of the check.

On top of that the rate law is written in activities rather than concentrations:

```
phi = k_f(T) * prod(a_i ^ e_fwd,i)  -  k_f(T)/K(T) * prod(a_i ^ e_bwd,i)
a_i = gamma_i * c_i / c_ref,i
```

which is what makes an apparent pKa shift with the salt gradient instead of staying at its
infinite-dilution value.

The [API reference][api-docs] documents every class and function, built from the
docstrings. The [documentation app][app-site] has the same reference, searchable, and sets
out the equations behind a reaction setup you pick: the balances, the rate law, the
activities and the temperature dependence. A symbol table names the argument that gives
each symbol, and the page downloads as LaTeX, and as a script that builds the model. It
runs in the browser, where the first visit takes a while as Python loads, and has
[a repository of its own][app], which tests it against main every day.

## Install

```sh
pip install thermodynamic-reactions
```

The package imports as `reactions`. It requires Python 3.10+, numpy and scipy;
`pip install "thermodynamic-reactions[plots]"` adds matplotlib for the figure helpers. To
work on it, install a clone in editable mode with the test dependencies:

```sh
pip install -e ".[dev]"
pytest
```

`simulate(method="ida")` also needs scikits.odes, which builds against an installed
SUNDIALS. Homebrew builds SUNDIALS with MPI, so on macOS the build needs Open MPI's
headers too:

```sh
brew install sundials
SUNDIALS_INST=$(brew --prefix sundials) CPATH=$(brew --prefix open-mpi)/include \
    pip install "thermodynamic-reactions[ida]"
```

The compiled reaction model in [`cpp/`][cpp] is part of the repository, not of the
package. It builds into the open-source [CADET](https://github.com/cadet/cadet-core) column
simulator; [`cpp/README.md`][cpp-readme] has the steps. Its integration tests additionally
need `h5py` and the built solver binary, either on `PATH` or named by `SIMULATOR_CLI`; they
skip themselves when it is not found.

## Equilibrium speciation

```python
import reactions as rx

model = rx.ReactionModel(
    components=[rx.Component("A"), rx.Component("B")],
    reactions=[rx.ThermodynamicReaction(
        "A <-> B", mode="equil", equilibrium_constant=rx.EquilibriumConstant(4.0),
    )],
)

c = rx.solve_equilibrium(model, c0={"A": 1000.0, "B": 0.0})
print(f"A = {c['A']:.1f}, B = {c['B']:.1f}")   # A = 200.0, B = 800.0
```

`mode="equil"` turns the reaction into an algebraic constraint rather than a fast ODE,
which is the right description for a proton transfer next to a transport timescale and
avoids forcing the integrator through a stiff relaxation.

`solve_equilibrium` also takes kinetic reactions and finds where their net flux vanishes,
the state a closed system relaxes to. A reaction with no such state, irreversible or
saturating, raises instead of being skipped.

The solve is Newton's method in ln(c). Each conserved total is held as the log of the
ratio between its positive and negative sides, which stays of order one even for a
proton balance of zero, as in a solution of a single acid, base or salt. Each reaction's
row of the Jacobian is its own exact gradient, so the Jacobian of a step costs one evaluation of the model however many
species there are. A reaction class or custom activity model that gives no derivative is
differenced instead. The rows of all thermodynamic reactions, ν·ln a − ln K, and their
gradients come from one matrix product each, with ln K worked out once per solve.
`simulate` runs the same solve at every step when a model has equilibrium reactions.
`solve_equilibrium_sweep` holds the proton activity with one more row of it, so `gamma(H+)`
settles with the composition and each pH takes a single solve.

## Kinetics with temperature dependence

`K(T)` follows van't Hoff and `k_f(T)` follows Arrhenius; the backward constant is derived
at every evaluation, so it tracks both.

```python
model = rx.ReactionModel(
    components=[rx.Component("A"), rx.Component("B")],
    reactions=[rx.ThermodynamicReaction(
        "A <-> B", mode="kinetic",
        equilibrium_constant=rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
        rate_constant=rx.RateConstantArrhenius(A=1e6, Ea=20e3),
    )],
)

result = rx.simulate(model, c0={"A": 1000.0, "B": 0.0}, t_span=(0.0, 100.0), T=310.0)
```

`T` may be a callable `T(t)` for a temperature programme. A scan will show the
concentrations lagging the instantaneous equilibrium whenever the ramp outruns `k_f` —
that lag is the physics, not a solver artefact.

Kinetic and equilibrium reactions can share a model. `simulate` integrates the kinetic
ones and holds every equilibrium reaction as a constraint at each time, so its
composition follows `K(T(t))` with no lag at all.

`method="ida"` integrates the same model as a DAE with SUNDIALS IDA: the equilibrium
constraints become algebraic rows beside the conserved totals that the kinetic reactions
move, and prescribed species enter as known functions of time. With the energy balance
below, the temperature is one more differential variable. The trajectories match the
default Radau path.

The model evaluates the fluxes of mass-action and kinetic thermodynamic reactions
together once three or more share a kind, from array operations over their stacked
exponents, and their gradients the same way. A large network then costs a few array
operations per evaluation rather than a loop over every reaction and species. Rate laws
and custom reactions are evaluated one at a time.

## Energy balance

Instead of prescribing the temperature, let the reactions set it. Passing
`solvent_composition` makes temperature a state of the batch, following
`ρCp(t) dT/dt = -Σ ΔrH_j(T) φ_j`, adiabatic unless it exchanges heat (below):

```python
water = rx.Component("water", species=[
    rx.Solvent("water", molar_mass=0.018, density=1000.0, heat_capacity=75.3)])
model = rx.ReactionModel(
    components=[rx.Component("A"), rx.Component("B"), water],
    reactions=[rx.ThermodynamicReaction(
        "A <-> B", mode="kinetic",
        equilibrium_constant=rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
        rate_constant=rx.RateConstantArrhenius(A=1e10, Ea=40e3),
    )],
)

result = rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 5.0), T=298.15,
                     solvent_composition={"water": 1.0})
print(f"{result['T'][-1]:.3f} K")   # 302.327 K
```

Each reaction supplies its `reaction_enthalpy`: from `K(T)` for a thermodynamic
reaction, from the temperature dependence of `kf/kr` for mass action, or as
`enthalpy=` for a rate law. The heat capacity comes from the solvent volume fractions,
which may be callables `x(t)`, so a solvent gradient changes it as it runs. Every
`simulate` result reports its temperature in `result["T"]`.

Equilibrium-mode reactions take part too. Each one shifts as the kinetic reactions,
the prescribed species and the temperature move its constraint, and the heat of that
shift counts. A pH programme therefore warms or cools a buffer through its heat of
protonation, and an equilibrium that warming pushes along takes up heat as it goes,
which adds to the heat capacity. `ReactionModel.energy_balance_rates` gives `dc/dt` and
`dT/dt` at any state on the equilibria. The start is equilibrated at `T` first, so `T`
is the temperature once the equilibria have settled.

A batch that is not insulated exchanges heat with its surroundings. `heat_transfer`
sets UA/V [W/(m³·K)] and adds `UA/V·(T_surroundings - T)` to the balance;
`T_surroundings`, the temperature of a bath or jacket, is a number or a programme
`T(t)` and defaults to the starting temperature:

```python
rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 100.0), T=298.15,
            solvent_composition={"water": 1.0}, heat_transfer=4.18e5)
```

The batch above warms to 301.5 K and then cools back to its bath with a time constant
of `ρCp / (UA/V) = 10 s`. A very large `heat_transfer` holds it at the bath's
temperature, where it runs as an isothermal simulation does.

For a model without equilibrium-mode reactions, `simulate` gives Radau, BDF and LSODA
the analytic Jacobian of the coupled system in `[c, T]`. `ReactionModel` exposes the
parts: `temperature_derivative` is the temperature column of the residual, which
`jacobian` leaves out, and `energy_balance_residual` and `energy_balance_jacobian` are
the coupled system and its Jacobian. The temperature
derivatives are closed forms for Arrhenius and polynomial rate constants and for van't
Hoff (with or without heat capacity) and polynomial equilibrium constants. They include
the change in the activity coefficients when the permittivity of the solvent makes them
temperature dependent. Tabulated constants and custom reactions or activity models are
differenced.

## Non-ideality

An activity model plus an ionic strength model make the apparent equilibrium
composition-dependent. Acetate at pH 4.76 in 150 mM salt:

```python
from reactions import common

model = rx.ReactionModel(
    components=[common.acetic_acid, rx.Component("H+", charge=+1)],
    reactions=common.acetic_acid_equilibria(),
    ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
    activity_coefficient=rx.ActivityCoefficientDavies(),
)
```

The ionic strength is resolved self-consistently: concentrations set `I`, `I` sets the
activity coefficients, and those shift the equilibrium that determines the
concentrations. The Davies and Debye-Hückel coefficients follow the temperature through
the permittivity of the solvent. They take it from the model's solvent, as `common.water`
provides, or from `epsilon_r=...`, which a mixture of solvents needs. Without either they
keep their 25 °C values and warn when used more than 5 K away from 25 °C.

Davies holds to an ionic strength of about 0.5 mol/L. `ActivityCoefficientSIT`, the
specific ion interaction theory that the OECD Nuclear Energy Agency (NEA) uses for its
thermochemical database, holds to about 3.5 mol/L. It adds to a Debye-Hückel term a sum
over the other ions, `log10(γ_i) = -z_i² D + Σ_k ε(i,k) m_k`. `common.SIT_EPSILON` has the
NEA's coefficients for H+, OH- and the ions of acetate, phosphate and citrate in sodium and
potassium chloride, which apply to species named `"Na+"`, `"K+"` and `"Cl-"`:

```python
nacl = rx.ReactionModel(
    components=[rx.Component("Na+", charge=+1), rx.Component("Cl-", charge=-1)],
    reactions=[],
    activity_coefficient=rx.ActivityCoefficientSIT(common.SIT_EPSILON),
)
gamma = nacl.make_aux(nacl.make_state({"Na+": 3000.0, "Cl-": 3000.0})).gamma
print(f"{(gamma[0] * gamma[1]) ** 0.5:.3f}")   # 0.700
```

That is the mean activity coefficient of NaCl at 3 mol/kg, as the model reads `c / 1000`
as the molality, a stand-in that is 2 % off in 1 mol/L NaCl and 6 % in 3 mol/L. Hamer and
Wu measured 0.714 (J. Phys. Chem. Ref. Data 1, 1047 (1972)); Davies, far past its range,
gives 1.37. The sum runs over the species of the model, so a salt medium has to be species
of it: a background ionic strength enters the Debye-Hückel term alone. That term follows
the temperature as Davies does, while `Ba` and `ε` keep their 25 °C values, as the NEA does
with `Ba`.

`reactions.common` carries literature data for water autoionization, acetate, phosphate,
citrate, Tris, HEPES and MOPS. Every buffer ionization comes with its pKa, reaction
enthalpy and heat capacity at 25 °C from the review by Goldberg, Kishore and Lennen
(J. Phys. Chem. Ref. Data 31, 231 (2002)), and water's autoionization with its enthalpy.
Water itself has its heat capacity and its permittivity from 0 to 100 °C (Malmberg and
Maryott, J. Res. Natl. Bur. Stand. 56, 1 (1956)). So a buffer drifts with temperature the
way a real one does; the comparison with the pH standards below shows how closely.

There are no ion pairs such as NaHPO4- or KHPO4- in `reactions.common`. Sodium and
potassium pair only weakly with the buffer anions. In dilute solution the Davies form
already takes that in, and so do the NEA's SIT coefficients at higher salt, which were
fitted without separate pairs. Adding them counts the pairing twice: with NIST's
constants at zero ionic strength (SRD 46: log K 1.07 for NaHPO4- and 0.88 for KHPO4-),
both phosphate standards below come out 0.08 to 0.09 too low with Davies, where without
them they are 0.013 and 0.005 too high. A pair can still be added like any other
reaction, such as `"Na+ + HPO4-2 <-> NaHPO4-"` with its species as a component.

## Fitting to measurements

`fit` finds the values that bring a model closest to measurements, by least squares. It
takes a function of those values, by name, that predicts each measurement: the function
builds the model from them and runs the solvers on it. Here the second pKa of phosphate
and its reaction enthalpy are fitted to the certified pH of the NIST phosphate standard
SRM 186g, 0.025 mol/kg each of KH2PO4 and Na2HPO4, from 5 to 50 °C:

```python
import numpy as np

standard = {"H2PO4-": 25.0, "K+": 25.0, "HPO4-2": 25.0, "Na+": 50.0}
t = np.array([5.0, 10, 15, 20, 25, 30, 35, 37, 40, 45, 50])
certified = [6.9515, 6.9229, 6.8989, 6.8796, 6.8640, 6.8526, 6.8435, 6.8408, 6.8372,
             6.8346, 6.8331]


def standard_pH(pKa2, dH2):
    first, _, third = common.phosphate_equilibria()
    second = rx.ThermodynamicReaction(
        "H2PO4- <-> HPO4-2 + H+", mode="equil",
        equilibrium_constant=rx.pKa(pKa2, dH=1e3 * dH2, dCp=-230.0),
    )
    model = rx.ReactionModel(
        components=[common.phosphate, common.H_plus, common.OH_minus, common.water,
                    rx.Component("Na+", charge=+1), rx.Component("K+", charge=+1)],
        reactions=[first, second, third, common.autoionization()],
        activity_coefficient=rx.ActivityCoefficientDavies(),
    )
    return [rx.equilibrium_pH(model, standard, T=273.15 + ti) for ti in t]


result = rx.fit(standard_pH, certified, initial={"pKa2": 7.198, "dH2": 3.6})
pKa2, dH2 = result.values["pKa2"], result.values["dH2"]
errors = result.standard_errors
print(f"pKa2 = {pKa2:.4f} ± {errors['pKa2']:.4f}")       # pKa2 = 7.1850 ± 0.0002
print(f"dH2 = {dH2:.2f} ± {errors['dH2']:.2f} kJ/mol")   # dH2 = 3.78 ± 0.02 kJ/mol
print(f"{np.abs(result.residuals).max():.4f}")           # 0.0013
```

With Goldberg's 7.198 and 3.6 kJ/mol the model is 0.011 to 0.017 above the standard, and
the fitted values bring it within 0.0013 at every temperature. The enthalpy lands within
0.2 kJ/mol of Goldberg's, but the pKa 0.013 below it: at an ionic strength of 0.1 mol/kg
it takes up the error of the Davies model, so a constant fitted this way belongs with the
activity model it was fitted with. The 1:3.5 standard, with 3.5 times as much HPO4-2 as
H2PO4-, gives 7.193.

The fit takes its derivatives from central differences, with steps relative to
max(1, |value|). That is why the enthalpy is in kJ/mol: give each value in units that
make it of order one, and a constant that spans decades through its logarithm, a pKa
rather than K, log10 k rather than k. A step that makes a solve fail is taken back and a
shorter one tried, and `bounds` keep the values where the model can be solved.

The standard errors and `result.covariance` come from the Jacobian at the best fit. With
`sigma`, the standard uncertainty of the measurements, they follow from it; without it,
as here, the scatter about the fit stands in for it, 0.0006 rms. Neither covers an error
that every measurement shares, such as the certificate's ±0.010. A value that the
measurements cannot fix, such as an enthalpy from a single temperature, comes out with an
enormous or infinite error.

`titration_curve` gives the pH of a sample after each addition of titrant, diluting it as
the titrant comes in, so a measured titration is fitted the same way. For 25 mL of 10 mM
acetic acid titrated with 0.1 M sodium hydroxide, it is
`rx.titration_curve(model, {"HAc": 10.0}, {"Na+": 100.0, "OH-": 100.0}, volumes, 25.0)`.
A time course from `simulate` fits rate constants, such as an Arrhenius `k_f` from runs
at several temperatures, through log10 of its value at 25 °C and `Ea` in kJ/mol.

## Running it inside a column simulation

`to_simulator_reaction` resolves the temperature dependence and emits the configuration
group for the `THERMODYNAMIC_REACTION` model in [`cpp/`][cpp]:

```python
unit = config["model"]["unit_001"]
unit["NREAC_LIQUID"] = 1
unit["liquid_reaction_000"] = rx.to_simulator_reaction(model, T=310.0)
```

Component order in the solver's unit operation must match `model.species_names`.

The model in `cpp/` takes every rate in activities, `c/c°`, so a `MassActionReaction`,
whose rate takes concentrations, goes over with `k_f` times `c°` to the power of each forward
exponent and `k_r` the same with the backward ones. Its rate is then the same in the solver.
It goes over only under `ActivityCoefficientIdeal`, since the solver would correct its rate
by activity coefficients the Python model never applies.

Species on a resin, such as the sites of an ion exchanger, are bound states of a particle
type instead. Name them in `bound`, and give `phase_ratio`, the liquid volume per solid
volume, which is `ε_p/(1 − ε_p)` in the pores of a particle:

```python
particle = config["model"]["unit_001"]["particle_type_000"]
particle["NREAC_CROSS_PHASE"] = 1
particle["cross_phase_reaction_000"] = rx.to_simulator_reaction(
    exchange, bound=["RNa", "R2Ca"], phase_ratio=0.75 / 0.25)
```

Here the model holds the bound species per liquid volume, so that its own batch keeps its
balances, and the export converts them to the solid volume of the solver. With every
species bound, the result is a reaction among the bound states, for a `solid_reaction_000`
group. Written into a group that does not fit it, a result stops the simulation with an
error that names the group it belongs in. Bound species carry no charge and have ideal
activities, and their reactions are kinetic, since the solver imposes rapid equilibrium in
the liquid only.

The transport solver has no energy balance, so temperature is a configuration value there
rather than a state variable. All temperature dependence is therefore resolved on this side
and handed over as plain numbers, which keeps one tested implementation of the
thermodynamics instead of a second one in C++. The temperature can still change from one
section of the simulation to the next: with one temperature per section,
`T=[298.15, 310.0]`, each section takes `K`, `k_f` and the activity coefficients at its
own. See [`cpp/README.md`][cpp-readme] for the build steps, the full field reference and
the Jacobian derivation.

Where a construct has no equivalent in the solver — an irreversible reaction, a
Michaelis-Menten rate law, a custom rate law or activity model — the export raises and
names the solver's reaction model to use instead, or says to keep it in Python.

## Examples

Each script in [`examples/`][examples] runs from the repository root, prints its numbers
and, with matplotlib installed, saves the figure shown here next to itself. The tests run
every one and check the numbers each script's docstring quotes, the column example only
where the built solver is available.

### A column with a salt gradient

[`examples/column_salt_gradient.py`][column-script] runs an acetate
buffer through a column while the salt in the feed ramps to 2000 mol/m³, with the proton
transfer held at rapid equilibrium throughout:

![p[H] against ionic strength for SIT, Davies and ideal activities][column-figure]

With SIT activities, which hold to about 3.5 M, p[H] first falls by 0.09 as the ionic
strength rises: the buffer keeps its acid/base ratio while the activity coefficients of the
ions drop, so the free proton concentration has to rise. Above about 0.4 M the specific
interactions of H⁺ with Cl⁻ and of Ac⁻ with Na⁺ take over, and near 2 M p[H] ends 0.09
above where it started. Davies follows SIT to within 0.02 up to its limit of about 0.5 M,
then overshoots: by the end it is 0.08 above SIT and past even the ideal value. With ideal
activities the same column shows no salt effect at all.

The column brings its initial state onto equilibrium itself;
[`cpp/README.md`][cpp-rapid-equilibrium] has where rapid equilibrium works. The column is
discretised with finite volumes, or with `--method DG` by discontinuous Galerkin: both take
about a second per activity model and differ by about 7e-5 in p[H], the error of the 100
finite-volume cells.

### A pH sweep through phosphate

[`examples/phosphate_ph_sweep.py`][phosphate-script] sweeps 10 mM phosphate
from pH 1 to 13.5 with `solve_equilibrium_sweep` and `buffer_capacity`, in ideal solution
and in 150 mM salt:

![Phosphate speciation and buffer capacity against pH, ideal and in 150 mM salt][phosphate-figure]

In salt the more highly charged form of each pair gains more from the ionic atmosphere,
so every crossing moves to lower pH: by 0.12, 0.36 and 0.62 units, the `-(2k-1)·A·f(I)`
that Davies gives for step k. The buffer capacity moves with them, so at physiological
salt phosphate buffers best near pH 6.8 rather than 7.2.

### An enzyme that acidifies its own buffer

[`examples/enzyme_in_a_buffer.py`][enzyme-script] hydrolyses 100 mM ethyl
acetate with an esterase that is active only between pKa 6 and 9 (`ModulatedRate` with
`BellModulator`), in 20 and 200 mM sodium phosphate made up at pH 7.5. The hydrolysis is
kinetic and the five proton transfers are held at equilibrium in the same model:

![pH, active enzyme and ester hydrolysed over four hours in 20 and 200 mM phosphate][enzyme-figure]

The strong buffer takes up all the acetic acid at pH 6.5 and the ester is gone within the
hour. The weak one runs out: the pH falls to 4.4, under 3 % of the enzyme stays active,
and less than half of the ester has been hydrolysed after four hours.

### A reaction that cannot keep up with its temperature programme

[`examples/temperature_cycle.py`][cycle-script] cycles an exothermic
`A <-> B` between 280 and 340 K, once a day, once every two hours and once every 15
minutes:

![Fraction of B against temperature and against time for three cycle periods][cycle-figure]

The relaxation time runs from about a second at 340 K to forty minutes at 280 K. The daily
cycle follows the equilibrium all the way round; the faster ones keep up while hot and fall
behind as they cool, and the 15-minute cycle freezes at 54 % B instead of returning to 84 %.

### Scaling up an exothermic batch

[`examples/reactor_scale_up.py`][scale-up-script] runs one exothermic
reaction with the energy balance on, in a 1 L, a 100 L and a 10 m³ vessel cooled through a
jacket at 25 °C. At the same shape the jacket area per volume falls as `V^(-1/3)`, while
the heat released per volume stays the same:

![Batch temperature and conversion in three vessels and an insulated batch][scale-up-figure]

The lab vessel stays within about 1 K of its jacket and converts 33 % in the first hour.
The plant vessel runs away to 26.5 K above its jacket, most of the 35.9 K adiabatic rise,
and converts 88 % in the same hour.

### The model against the pH standards

[`examples/ph_standards.py`][standards-script] makes up the standard buffers that define
the pH scale from `reactions.common`, with Davies activities, and compares their pH with
the certified values: the NIST phosphate standards from 5 to 50 °C, the NBS Tris/Tris·HCl
standard from 0 to 50 °C and potassium dihydrogen citrate at 25 °C:

![Model and certified pH of the phosphate and Tris standards against temperature, and their difference][standards-figure]

At 25 °C the model is within 0.02 of all four standards, where ideal activities would put
phosphate 0.33 too high. Away from 25 °C the reaction enthalpies and heat capacities move
it with temperature, and the permittivity of water moves the Davies coefficient. Tris
follows its standard's fall of 1.40 pH units from 0 to 50 °C, staying 0.018 to 0.021 low.
Phosphate falls by 0.112 between 5 and 50 °C where its standards fall by 0.118, so each
standard stays within 0.004 of its difference at 25 °C, and the 1:3.5 one inside the
certificate's ±0.010 throughout.

## What is in here

| Module | Contents |
|--------|----------|
| `core` | `Species`, `Solute`, `Solvent`, `Component`, `State`, `AuxiliaryState` |
| `stoichiometry` | reaction-string parser producing the stoichiometric matrix and exponents; `<->` is reversible, `->` one-way |
| `equilibrium` | fixed, van't Hoff, van't Hoff with heat capacity, polynomial, tabulated, custom, `pKa` |
| `rate_constants` | fixed, Arrhenius, polynomial, tabulated |
| `ionic_strength` | ideal, background, fixed |
| `activity` | ideal, extended Debye-Hückel, Davies, SIT, custom |
| `rate_laws` | Michaelis-Menten, Hill, custom; `ModulatedRate` with `BellModulator` for pH-dependent enzyme activity |
| `reactions` | `MassActionReaction`, `ThermodynamicReaction`, `EnzymaticReaction`, `CustomReaction`, `ReactionModel` with `residual`, its analytic `jacobian` and `temperature_derivative`, `energy_balance_residual` / `energy_balance_jacobian`, and `energy_balance_rates` |
| `solver` | `solve_equilibrium`, `simulate` with scipy's integrators or SUNDIALS IDA (`method="ida"`) |
| `formulation` | `Solution`, turning a buffer recipe into initial and prescribed concentrations |
| `common` | buffer systems with published thermodynamic data, and SIT coefficients for their ions in sodium and potassium chloride |
| `analysis` | `speciation_fractions`, `solve_equilibrium_sweep` (proton activity held at 10^-pH), `buffer_capacity` per component, `equilibrium_pH`, `titration_curve` |
| `fitting` | `fit`, least squares of named values against measurements, with their standard errors and covariance in a `FitResult` |
| `plots` | `setup_figure` and a colour-blind-safe `COLORS` palette; needs matplotlib, from the `plots` extra |
| `simulator` | `to_simulator_reaction` |

The C++ reaction model and the patches that build it into the solver live in [`cpp/`][cpp].

Concentrations are in mol/m³ throughout, matching the solver. Solutes use the Henry
convention with `c_ref = 1000 mol/m³`; solvents use the Raoult convention with `c_ref` from
the density, so a solvent sits near unit activity instead of near 10⁵.

A `Component` is the conserved entity and a `Species` is one of its forms — phosphate is
one component with four protonation states. Conservation laws are derived as the left null
space of the stoichiometric matrix rather than being declared, so they stay correct when
reactions are added.

## Validation

579 tests, including the reference cases:

- `K = 4` with 1000 mol/m³ of A gives exactly 200/800
- Davies `gamma(H+)` at `I = 150 mM`, 25 °C is 0.7600
- van't Hoff `K` falls from 7.80 at 298.15 K to 4.497 at 320 K
- phosphate's apparent pKa values move from 2.148 / 7.198 / 12.35 to 1.910 / 6.721 /
  11.635 at `I = 150 mM`
- the pH of a single acid, base or salt in water, from acetic acid and KH2PO4 to Tris
  hydrochloride, matches the root of its charge balance to 1e-8
- every buffer in `reactions.common` has the pKa, reaction enthalpy and heat capacity of
  its source at 25 °C, and follows that source's temperature equation from 0 to 50 °C
- the permittivity of `common.water` reproduces its source's table from 0 to 100 °C, and
  in water the Davies and Debye-Hückel coefficients keep their 25 °C values at 25 °C
- SIT gives the mean activity coefficients of NaCl and HCl that Hamer and Wu measured from
  0.1 to 3 mol/kg to within 0.01 in log10, and its `A` in water follows the NEA's table from
  0 to 50 °C to 0.002
- at 25 °C the NIST phosphate and Tris standards and potassium dihydrogen citrate come out
  within 0.02 of their certified pH; from 0 to 50 °C Tris falls by 1.399 against its
  standard's 1.401, and from 5 to 50 °C phosphate falls by 0.112 against 0.118
- `titration_curve` gives the exact curve of a weak acid titrated with a strong base, the
  sample diluted as the base comes in, to 1e-9 mL. `fit` recovers the pKa from it, and an
  Arrhenius `k_f` and `Ea` from time courses at three temperatures through `simulate`, with
  the standard errors and covariance of the exact Jacobian to 1e-6 and 1e-5
- kinetic trajectories relax onto the independently solved equilibrium
- conserved moieties from the null space match the expected mass balances
- the analytic `ReactionModel.jacobian` matches finite differences of the residual to
  about 1e-9, activity coupling and SIT's interaction sum included
- `temperature_derivative` and `energy_balance_jacobian` match finite differences to
  about 1e-9, including the drift of the activity coefficients with the permittivity
- the documented adiabatic run heats from 298.150 K to 302.327 K with c_B reaching
  873.74 mol/m³, and holds `ρCp·T + ΔH·c_B` constant to about 1e-15
- with equilibrium-mode reactions the batch holds `ρCp·T + Σ h_i c_i` constant to the
  integration tolerance, a fast kinetic version of the same reaction converges onto it
  as 1/kf, and an equilibrium that only takes up heat lowers the temperature rise by
  the heat capacity it adds
- with heat exchange a batch cools to its surroundings, or follows a ramped bath, as
  Newton's law of cooling gives to about 1e-9, and an equilibrium lengthens the time
  constant by the heat capacity it adds
- `method="ida"` reproduces the documented `c_A(3 s) = 200.4425` and holds every
  equilibrium to 1e-10 along the trajectory, agreeing with Radau. With the energy
  balance it reproduces the documented 302.327 K, and at tight tolerances it follows
  Radau's temperatures to 1e-6 K or better, through equilibrium shifts, a pH programme
  and heat exchange
- every example in `examples/` except the column one runs and gives the numbers its
  docstring quotes; phosphate's crossings in salt move by the Davies shift at their own
  ionic strength to 1e-4, and the insulated batch heats by `ΔH·c / ρCp` as it converts

CI runs the suite and pyflakes on every pull request: on Linux for Python 3.10 to 3.15,
and on macOS with SUNDIALS from Homebrew so that the IDA tests run too. Every test job
measures the branch coverage of the package and reports it to Codecov, which merges them
and posts the coverage of the lines each change touches. A last job combines the same
data and posts the coverage of the whole package, and its change against main, as the
`coverage/project` status, counted as Codecov counts it. The integration tests need the
built solver, so they run locally only. Publishing a GitHub release builds the package,
checks it and uploads it to PyPI, and every push to main rebuilds the API reference from
the docstrings and publishes it.

The C++ model is checked separately against the solver's own machinery: bit-identical to
its `MASS_ACTION_LAW` model in the ideal limit with `c_ref = 1`, analytic Jacobian matching
automatic differentiation to ~1e-16, and steady states agreeing with the Python equilibrium
solver through an exported configuration. In a column under a salt gradient, every outlet
state is already an equilibrium of the Python solver at its own ionic strength, to within
1e-9. With SIT the source terms match Python's to 1e-12 in 2 M salt, and a column whose
feed salt ramps to 2 M keeps every outlet state at the Python equilibrium to within 1e-9
as well. On the bound phase, a reaction among bound states relaxes at its analytic rate to
1e-8. Calcium exchanging for sodium on a resin has the Python model's source terms to 1e-12
and comes to rest at its equilibrium to 1e-10, with Davies and with SIT in 1 M salt, while
the analytic Jacobian matches automatic differentiation to 1e-11. In a column the same
exchange loads the resin to the Python equilibrium, and the balances close to 1e-6.
Driven by an external function that rises with time, `EXT_THERMODYNAMIC_REACTION` follows
its exact solution to 1e-8, as the solver's own `EXT_MASS_ACTION_LAW` does once the solver
is patched to hand the function on. Held at a constant value, it matches the plain model to
1e-12 on a resin in a tank and in two column models.

## Scope

This computes reaction source terms. Transport, discretisation and time integration belong
to the transport solver — the point of the C++ model is to hand these terms to a solver
that already does all of that well. Standalone `simulate` is for a well-mixed batch, useful
for checking a mechanism before putting it in a column.

## License

GPL-3.0-or-later; see [LICENSE][license]. The C++ reaction model in `cpp/` is built against
a GPL v3 solver and keeps that project's copyright header, as
[`cpp/README.md`][cpp-license] explains.

<!-- Absolute links, so that they also work on PyPI, which shows this file on its own. -->
[api-docs]: https://yuvraj2710.github.io/thermodynamic-reactions/
[app]: https://github.com/Yuvraj2710/thermodynamic-reactions-app
[app-site]: https://yuvraj2710.github.io/thermodynamic-reactions-app/
[cpp]: https://github.com/Yuvraj2710/thermodynamic-reactions/tree/main/cpp
[cpp-readme]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/cpp/README.md
[examples]: https://github.com/Yuvraj2710/thermodynamic-reactions/tree/main/examples
[column-script]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/examples/column_salt_gradient.py
[column-figure]: https://raw.githubusercontent.com/Yuvraj2710/thermodynamic-reactions/main/examples/column_salt_gradient.png
[cpp-rapid-equilibrium]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/cpp/README.md#where-rapid-equilibrium-works
[phosphate-script]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/examples/phosphate_ph_sweep.py
[phosphate-figure]: https://raw.githubusercontent.com/Yuvraj2710/thermodynamic-reactions/main/examples/phosphate_ph_sweep.png
[enzyme-script]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/examples/enzyme_in_a_buffer.py
[enzyme-figure]: https://raw.githubusercontent.com/Yuvraj2710/thermodynamic-reactions/main/examples/enzyme_in_a_buffer.png
[cycle-script]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/examples/temperature_cycle.py
[cycle-figure]: https://raw.githubusercontent.com/Yuvraj2710/thermodynamic-reactions/main/examples/temperature_cycle.png
[scale-up-script]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/examples/reactor_scale_up.py
[scale-up-figure]: https://raw.githubusercontent.com/Yuvraj2710/thermodynamic-reactions/main/examples/reactor_scale_up.png
[standards-script]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/examples/ph_standards.py
[standards-figure]: https://raw.githubusercontent.com/Yuvraj2710/thermodynamic-reactions/main/examples/ph_standards.png
[license]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/LICENSE
[cpp-license]: https://github.com/Yuvraj2710/thermodynamic-reactions/blob/main/cpp/README.md#license
