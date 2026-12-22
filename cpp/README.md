# `THERMODYNAMIC_REACTION` reaction model

A dynamic reaction model for the column transport solver that evaluates activity-based
mass action kinetics, with the backward rate constant derived from the equilibrium constant
rather than supplied independently:

```
phi = k_f * prod(a_i ^ e_fwd,i)  -  (k_f / K) * prod(a_i ^ e_bwd,i)
a_i = gamma_i * c_i / c_ref,i
```

Because `k_r` is always `k_f / K`, detailed balance holds by construction — it is not a
property of a well-chosen parameter set that calibration can break.

The reaction runs in the liquid, among the bound states of a particle type, or between the
two, as on an ion exchanger; see [Liquid, bound states or both](#liquid-bound-states-or-both).

## Installing into a solver checkout

```sh
SOLVER=/path/to/solver-checkout

cp src/ThermodynamicReaction.cpp "$SOLVER/src/libcadet/model/reaction/"
git -C "$SOLVER" apply "$PWD/register-thermodynamic-reaction.patch" \
    "$PWD/pass-external-functions-to-reactions.patch" \
    "$PWD/initialize-solid-phase-residual.patch" \
    "$PWD/bound-state-parameter-ids.patch" \
    "$PWD/solid-reaction-group-sizes.patch" \
    "$PWD/particle-reaction-parameters.patch" \
    "$PWD/ad-directions-for-rapid-equilibrium.patch" \
    "$PWD/mass-action-law-gradient.patch"

cmake --build "$SOLVER/build" --target cadet-cli
```

The patches are made against the solver's `master` at `e4f5c6a3` (2026-12-16). The solver
reorganised the sources of its unit operations on 2026-12-11 and renamed its unit types and
several input fields on 2026-12-15, so an older checkout does not take these patches, and
the configurations here use the new names: `COLUMN`, `STIRRED_TANK`,
`GEOMETRY = "CYLINDER"` and `FLOW_DIRECTION`.

The first patch makes the two registration edits the solver requires for any new reaction model:

| File | Change |
|------|--------|
| `src/libcadet/CMakeLists.txt` | adds the source to `LIBCADET_REACTIONMODEL_SOURCES` |
| `src/libcadet/ReactionModelFactory.cpp` | declares and calls `registerThermodynamicReaction()` |

The second fixes the solver for every `EXT_` reaction model, its own included. Its unit
operations hand the external functions to their binding models but not to their reaction
models, so an `EXT_` reaction finds none and crashes at its first evaluation. The patch
gives the solver's `ReactionSystem` a `setExternalFunctions`, which each unit operation calls
for the reactions of its own liquid and of each particle type. Everything but
`EXT_THERMODYNAMIC_REACTION` runs without it.

The third fixes the solver's particle kernel for every reaction among bound states, its
own `MASS_ACTION_LAW` included. The kernel leaves it to the binding model to set the
residual of the bound states, but `NONE`, the binding model of bound states that only a
reaction moves, leaves it as it was. The reaction then adds to what the last evaluation
left there, derivatives by the parameters included. A parameter sensitivity of the
reaction in a column with pores comes out twice the true value with automatic
differentiation and orders of magnitude off with the analytic Jacobian. With the analytic
Jacobian in a `COLUMN` with FV and the arrow-head optimisation on, the default for FV, a
run also takes several times as long as with automatic differentiation, and ends about the
integration tolerances away from it. The patch sets that residual to zero before the
binding model's turn.

The fourth fixes the solver's `MASS_ACTION_LAW_CROSS_PHASE`, which names a row of its
bound-state matrices, such as `MAL_STOICHIOMETRY_SOLID`, by the component and bound state
it belongs to. The solver's helper for it takes the wrong component for every bound state
but the first of its component, and for the first one of a component right after one
without bound states, so a sensitivity to such a row is refused as an unknown parameter.
This model maps those rows itself and runs the same without it.

The fifth fixes the solver's `MASS_ACTION_LAW` and `MICHAELIS_MENTEN` in a
`solid_reaction_XXX` group, where its documentation gives them a row for each bound
state. They sized their matrices and their parameters per component by `NCOMP` instead,
so they were configured only where a particle type had as many bound states as
components, and refused anywhere else. The patch has the solver's `ReactionSystem` tell
each reaction model whether it sits in a solid group, before the model sizes itself, and
the two take a row for each bound state there. A sensitivity names a row of
`MAL_STOICHIOMETRY` there by its component and bound state, and a row of
`MICHAELIS_MENTEN`'s by its index among the bound states. This model reads
`THERMO_STOICHIOMETRY_SOLID` and runs the same without it.

The sixth fixes the parameter sensitivities of every reaction of a particle type, the
solver's own included, in `STIRRED_TANK` and in a `COLUMN` with DG, with FV and
`FV_ARROW_HEAD_OPTIMIZATION = 0`, or in two dimensions. These unit operations keep the
reactions of a particle type in its particle model, where no parameter lookup searched,
so a sensitivity to a parameter of a `liquid_reaction_XXX`, `solid_reaction_XXX` or
`cross_phase_reaction_XXX` group of `particle_type_XXX` was refused as an unknown
parameter. Only FV with the arrow-head optimisation on found it. The patch has the base
class of the solver's unit operations search those reactions as well, after the
reactions of the unit's own liquid. Everything but these sensitivities runs the same
without it.

The seventh fixes the AD Jacobian of a `COLUMN` with a rapid equilibrium in its liquid,
the solver's own `MASS_ACTION_LAW` included, with DG or with FV and
`FV_ARROW_HEAD_OPTIMIZATION = 0`. The conserved moiety rows of a rapid equilibrium widen
the band of the bulk Jacobian, and with it the AD directions that seed it, but the column
counted those directions before it configured its reactions, and so seeded the band with
too few. The integrator then failed with `IDA_CONV_FAIL`, at `t = 0` from a state at
equilibrium. The patch counts them again once the reactions are configured. The
analytic Jacobian runs the same without it.

The eighth fixes the analytic Jacobian of the solver's `MASS_ACTION_LAW`. Its rate keeps a
concentration at or below zero with exponent 1 as it is, as this model does, but its
Jacobian took that concentration as zero, and so dropped the derivatives of the term by
the other species. Only a discretisation that overshoots takes a concentration below
zero, such as DG at a front: in a column fed A into a bed of B, with `A + B <-> C`, the
runs with the analytic Jacobian and with AD ended 3.2e-10 apart. This model runs the same
without it.

The paths, the build target and the binary name are the solver's own and cannot be renamed
from this side.

Verify the build picked the model up by running the integration tests from the repository
root:

```sh
SIMULATOR_CLI="$SOLVER/build/bin/cadet-cli" pytest tests/test_simulator_integration.py
```

## Configuration

Set `TYPE` to `THERMODYNAMIC_REACTION`, or `EXT_THERMODYNAMIC_REACTION` to drive
`THERMO_KFWD` and `THERMO_KEQ` from external functions.

| Field | Shape | Default | Meaning |
|-------|-------|---------|---------|
| `THERMO_STOICHIOMETRY` | `n_comp * n_reac` | see below | stoichiometric matrix of the liquid, row-major, one row per component |
| `THERMO_STOICHIOMETRY_SOLID` | `n_bound * n_reac` | see below | stoichiometric matrix of the bound states, row-major, one row per bound state |
| `THERMO_KFWD` | `n_reac` or `n_sec * n_reac` | required | forward rate constant |
| `THERMO_KEQ` | `n_reac` or `n_sec * n_reac` | required | equilibrium constant, must be positive |
| `THERMO_EXPONENTS_FWD` | `n_comp * n_reac` | elementary | forward activity exponents |
| `THERMO_EXPONENTS_BWD` | `n_comp * n_reac` | elementary | backward activity exponents |
| `THERMO_EXPONENTS_FWD_SOLID` | `n_bound * n_reac` | elementary | forward activity exponents of the bound states |
| `THERMO_EXPONENTS_BWD_SOLID` | `n_bound * n_reac` | elementary | backward activity exponents of the bound states |
| `THERMO_CHARGE` | `n_comp` | `0` | charge number, used for ionic strength |
| `THERMO_CREF` | `n_comp` | `1000` | reference concentration [mol/m^3], must be positive |
| `THERMO_CREF_SOLID` | `n_bound` | `1000` | reference concentration of the bound states [mol/m^3 solid], must be positive |
| `THERMO_PHASE_RATIO` | scalar | required across the phases | liquid volume per solid volume, `beta` |
| `THERMO_ACTIVITY_MODEL` | string | `IDEAL` | `IDEAL`, `DEBYE_HUECKEL`, `DAVIES` or `SIT` |
| `THERMO_DH_A` | scalar or `n_sec` | `0.509` | Debye-Hückel `A` [L^0.5/mol^0.5] |
| `THERMO_DH_B` | scalar or `n_sec` | `3.28e9` | Debye-Hückel `B` [1/m], `DEBYE_HUECKEL` only |
| `THERMO_DH_A_ION` | scalar | `3.0e-10` | ion diameter [m], `DEBYE_HUECKEL` only |
| `THERMO_SIT_EPSILON` | `n_comp * n_comp` | required with `SIT` | interaction coefficients `eps` [kg/mol], symmetric, row-major |
| `THERMO_SIT_BA` | scalar | `1.5` | `B * a` of the SIT Debye-Hückel term [kg^0.5/mol^0.5], `SIT` only |
| `THERMO_IONIC_STRENGTH_BG` | scalar | `0` | background ionic strength [mol/m^3] |
| `THERMO_TEMPERATURE` | scalar or `n_sec` | `298.15` | operating temperature [K], reported only |
| `IS_KINETIC` | `n_reac` | `1` | `0` makes the reaction a rapid-equilibrium constraint |

The model takes `THERMO_KEQ` as given. Where reactions close a cycle, their values have to
multiply to one in every section, or the reactions turn around the cycle for ever.
`ReactionModel` checks that before `to_simulator_reaction` writes them out, but a
configuration written by hand is not checked.

The ionic strength used for the activity coefficients is the background value plus the
local composition, `I = I_bg + 0.5 * sum(c_i * z_i^2)`, so an activity correction
responds to a salt gradient travelling through the column.

`SIT`, the specific ion interaction theory, holds to about 3.5 mol/L where Davies stops at
0.5. It adds an interaction sum to a Debye-Hückel term:

```
log10(gamma_i) = -A * z_i^2 * sqrt(I) / (1 + Ba * sqrt(I))  +  sum_k eps_ik * c_k / 1000
```

with `I` in mol/L and `c_k / 1000` standing in for the molality. The sum runs over the
components, so the ions of a salt medium count only as components; a background ionic
strength enters the Debye-Hückel term alone.

`n_bound` is the number of bound states of the particle type, all components together.
`n_sec` is the number of sections of the simulation, for a temperature that changes
between them; see [A temperature for each section](#a-temperature-for-each-section).

With `IS_KINETIC = 0` the reaction becomes an algebraic constraint and the solver's
conserved moiety reformulation takes over; `THERMO_KFWD` then cancels out of the constraint
and any positive value gives the same answer.

### External functions

`EXT_THERMODYNAMIC_REACTION` takes `EXT_THERMO_KFWD` and `EXT_THERMO_KEQ` in place of
`THERMO_KFWD` and `THERMO_KEQ`, one value per reaction, each with `_T`, `_TT` and `_TTT`
coefficients of the same shape. The constants are cubic in the value `v` of an external
function where and when the reaction is evaluated:

```
k_f = EXT_THERMO_KFWD + EXT_THERMO_KFWD_T * v + EXT_THERMO_KFWD_TT * v^2 + EXT_THERMO_KFWD_TTT * v^3
```

and `K` alike. `EXTFUN` gives the index of the function among the `source_XXX` groups under
`/input/model/external`: one index for both constants, or one for `k_f` followed by one for
`K`. Since the value is known only as the simulation runs, nothing checks that `K` stays
positive. The solver needs the second patch above for this.

The solver hands every model the external functions once before it has read them, and
then logs, once for each constant, that index 0 "exceeds number of passed external
functions (0), external dependence is ignored". Its own `EXT_` binding models log the same.
The functions it reads next take effect all the same.

### Where rapid equilibrium works

The reformulation has to be implemented by the hosting unit operation, so `IS_KINETIC = 0`
is not available everywhere:

| Unit operation | Rapid equilibrium |
|----------------|-------------------|
| `STIRRED_TANK` | yes |
| `COLUMN` without particles, FV or DG | yes |
| `COLUMN` with particles, DG, or FV with `FV_ARROW_HEAD_OPTIMIZATION = 0` | yes |
| `COLUMN` with particles, FV with the arrow-head optimisation on | rejected at setup |

With particles, FV with the arrow-head optimisation on, its default, selects a specialised
unit that rejects the reaction, so the switch has to be set to 0 there. DG needs no switch:
`SPATIAL_METHOD = "DG"` with `POLYDEG` and `NELEM` in the `discretization` group. Other
units, such as two-dimensional columns and the multichannel model, were not checked.

Consistent initialisation moves `INIT_C`, and `INIT_CP` in the particles, each onto the
equilibrium of its own totals, so neither has to be at equilibrium to start with. Nor does
the feed, which the column equilibrates as it flows in. A step in temperature moves the
state onto the new equilibrium the same way. The start may be dilute or empty, too. The
model scales each constraint by the smallest reference concentration among the states of
its reaction, so a dilute state does not leave it too small beside the conservation rows
that consistent initialisation solves with it. An ionic strength that a Newton step takes
below zero counts as zero. [`examples/column_salt_gradient.py`](../examples/column_salt_gradient.py)
runs with FV (100 cells) or, given `--method DG`, with DG (degree 4 on 20 elements); both
take about a second per activity model and differ by about 7e-5 in p[H].

Two cases still fail in the solver, with its own `MASS_ACTION_LAW` as well:

- With DG of degree 2 or more, a feed that carries the reacting species into a bed with
  none or little of them fails soon after the start. DG overshoots around a front it does
  not resolve, and ahead of this one that takes the totals the reaction conserves below
  zero. Past a margin set by the equilibrium constant, a reaction with more than one
  reactant or product has no equilibrium for such totals. A kinetic reaction runs away
  there instead, since the product of two concentrations below zero is positive, so a
  large `THERMO_KFWD` does not help. In the salt-gradient example this fails from a bed
  that holds a hundredth of the feed, but not from one that holds a tenth. FV runs it, and
  so does DG of degree 1 (`POLYDEG = 1`), with 50 elements in about the time FV takes.
- With water and its autoionization among the reactions, the solver's default consistency
  solver does not bring an `INIT_C` off equilibrium onto it, and the integrator fails at
  `t = 0`. `SOLVER_NAME = "ATRN_RES"` in a `consistency_solver` group does, placed in the
  unit's group for `STIRRED_TANK` and in `discretization` for `COLUMN`. Otherwise compute
  `INIT_C` with `reactions.solve_equilibrium`.

Where rapid equilibrium is unavailable, use a kinetic reaction with a large `THERMO_KFWD`.
Since `k_r` is derived as `k_f / K`, a fast kinetic reaction relaxes onto the same
equilibrium rather than one set by an independently chosen backward rate.

### Example

`A <-> B-` with Davies activities in a 150 mol/m^3 background salt:

```python
reaction = {
    "TYPE": "THERMODYNAMIC_REACTION",
    "THERMO_STOICHIOMETRY": [-1.0, 1.0],
    "THERMO_KFWD": [1.0],
    "THERMO_KEQ": [2.0],
    "THERMO_CHARGE": [0.0, -1.0],
    "THERMO_ACTIVITY_MODEL": "DAVIES",
    "THERMO_IONIC_STRENGTH_BG": 150.0,
}
```

The Python package in this repository generates exactly this group from a declarative
model, resolving any temperature dependence first — see `reactions.to_simulator_reaction`.

## Liquid, bound states or both

The stoichiometries given decide where the reaction runs:

| Given | The reaction runs | Group |
|-------|-------------------|-------|
| `THERMO_STOICHIOMETRY` | in the liquid | `liquid_reaction_XXX` of the unit or of a particle type |
| `THERMO_STOICHIOMETRY_SOLID` | among the bound states of a particle type | `solid_reaction_XXX` |
| both | between a particle type's liquid and its bound states | `cross_phase_reaction_XXX` |

A reaction in a group that does not fit its fields is refused before the simulation
integrates, with an error that names the group it belongs in. The one misplacement that
gets through is a reaction of the liquid in a `solid_reaction_XXX` group, or of the bound
states in a `liquid_reaction_XXX` group, when the particle type has as many bound states as
components. The docstring of `to_simulator_reaction` says which group its result is for.

The rows are the components followed by the bound states, in the solver's order: component
by component, as `NBOUND` counts them. A bound state has an ideal activity,
`a_j = q_j / q_ref,j` with `q_ref` from `THERMO_CREF_SOLID`, and no part in the ionic
strength, which is that of the liquid. With bound states alone `THERMO_ACTIVITY_MODEL` has to
be `IDEAL`.

Across the phases the rate `phi` is per liquid volume, while a bound state is held per solid
volume. The liquid rows get `nu_i * phi` and the bound rows `beta * nu_j * phi`, with `beta`
from `THERMO_PHASE_RATIO`, so that the moles the liquid gives up are the moles the bound
states take up. In the pores of a particle `beta = eps_p / (1 - eps_p)`; in a stirred tank
whose particles are in rapid equilibrium with its liquid (`HAS_FILM_DIFFUSION = 0`) it is
`V_l / (V_s * d_j)`, from `INIT_LIQUID_VOLUME`, `CONST_SOLID_VOLUME` and
`PAR_TYPE_VOLFRAC`, for as long as the liquid volume stays where it started. Among the
bound states alone both sides of the balance are in the solid, and no ratio enters.

The solver imposes rapid equilibrium in the liquid only, so with
`THERMO_STOICHIOMETRY_SOLID` every reaction has to be kinetic. A large `THERMO_KFWD` relaxes
onto the same equilibrium, as above.

`Ca2+ + 2 RNa <-> R2Ca + 2 Na+` on an ion exchanger with `eps_p = 0.75`, where the
components are Na+, Ca2+ and Cl- and `NBOUND = [1, 1, 0]` makes RNa and R2Ca the bound
states:

```python
particle["NREAC_CROSS_PHASE"] = 1
particle["cross_phase_reaction_000"] = {
    "TYPE": "THERMODYNAMIC_REACTION",
    "THERMO_STOICHIOMETRY": [2.0, -1.0, 0.0],
    "THERMO_STOICHIOMETRY_SOLID": [-2.0, 1.0],
    "THERMO_KFWD": [1e6],
    "THERMO_KEQ": [4.0],
    "THERMO_CHARGE": [1.0, 2.0, -1.0],
    "THERMO_CREF_SOLID": [3000.0, 3000.0],
    "THERMO_PHASE_RATIO": 3.0,
    "THERMO_ACTIVITY_MODEL": "DAVIES",
}
```

`THERMO_CREF_SOLID` is `beta * 1000` here because the Python model this came from holds the
sites per liquid volume; `to_simulator_reaction(model, bound=["RNa", "R2Ca"],
phase_ratio=3.0)` writes the group from it.

## Temperature

The transport solver has no energy balance: its reaction residual signature carries no
temperature, and a column position is purely spatial. `THERMO_TEMPERATURE` is therefore a
configuration value, and the model does **not** apply van't Hoff or Arrhenius corrections
itself. Resolve `K(T)` and `k_f(T)` before writing the configuration — the Python bridge
does this — so there is one tested implementation of the thermodynamics rather than a
second one in C++. The bridge writes `THERMO_DH_A` and `THERMO_DH_B` at that temperature
too, from the permittivity of the model's solvent, which `common.water` provides. SIT's
`THERMO_SIT_BA` and `THERMO_SIT_EPSILON` keep their 25 °C values, as the NEA does with `Ba`.

The model logs a warning if `THERMO_TEMPERATURE` is more than 5 K away from 25 °C while
`THERMO_DH_A` is left at its 25 °C default, since the Debye-Hückel coefficient is itself
temperature dependent.

### A temperature for each section

The residual does carry the index of the current section, so the temperature can change
from one section to the next, as in a column run that steps it. `THERMO_KFWD` and
`THERMO_KEQ` then hold one value per reaction in each section, section by section, and
`THERMO_TEMPERATURE`, `THERMO_DH_A` and `THERMO_DH_B` one per section. Each of these fields
either holds for every section or gives values for each, and those that give values for
each have to agree on how many sections there are. The solver does not tell a reaction how
many sections the simulation has, so values for too few are refused when the simulation
reaches the first section they lack. `to_simulator_reaction(model, T=[T_0, T_1, ...])`
writes them all, each section's at its own temperature.

With rapid equilibrium the state is off the new equilibrium when the temperature steps. The
consistent initialisation of the stirred tank, and of the column, moves it there as the
section starts.

`EXT_THERMODYNAMIC_REACTION` takes one value per reaction, since its external function
already varies them over time.

## Implementation notes

- Follows the structure of the solver's `MassActionLawReaction.cpp`: a codegen block
  declares the parameter handler, and the reaction-model boilerplate macro generates the
  virtual dispatch onto the templated `*Impl` methods.
- The analytic Jacobian carries the activity coupling term. Changing one concentration
  changes the ionic strength, which changes *every* activity coefficient, so
  `d phi / d c_k` picks up a contribution through `d ln(gamma) / dI * dI / d c_k`, with
  `dI / d c_k = z_k^2 / 2`. With `SIT` it also carries the interaction sum,
  `d ln(gamma_i) / d c_k = ln(10) * eps_ik / 1000` at fixed `I`.
  `tests/test_simulator_integration.py` checks it against the solver's own automatic
  differentiation on a monovalent and a higher-order multivalent reaction, with `SIT`
  on a reaction whose product ions interact, across the phases on an ion exchange with
  `DAVIES` and with `SIT`, and, through the forward sensitivities that are solved with it,
  across a temperature step.
- The three phases share one implementation of the flux and its Jacobian, over the
  components followed by the bound states; a bound state differs only in having no charge
  and no interaction coefficients. The solver passes a reaction among bound states the
  bound states alone, and a reaction across the phases the liquid and the bound states
  separately, each with its own residual and Jacobian rows.
- The solver does not tell a reaction which group it sits in, other than through the fifth
  patch above, which this model does not rely on, and ignores what its residual returns.
  Each group calls the model in its own way, though: a liquid group calls the flux
  methods with the components, a solid group calls them with the bound states, and a
  cross-phase group calls the combined methods. The model checks each call against its
  stoichiometries and throws on a mismatch. Since the simulator evaluates the residual
  before it integrates, a misplaced reaction stops the run at the start. The check cannot
  tell the two flux calls apart when there are as many bound states as components.
- A parameter sensitivity names a row of `THERMO_STOICHIOMETRY_SOLID` by component and bound
  state. The model maps those to rows itself, so that it does not depend on the fourth patch
  above, which fixes the solver's helper for it.
- It names a value of `THERMO_KFWD` or `THERMO_KEQ` given for each section by reaction and
  section, `SENS_REACTION` and `SENS_SECTION`. The parameter handler would count every value
  as a reaction of its own, so the model registers these itself. The reactions of a unit's
  own liquid are under particle type 0, `SENS_PARTYPE = 0`, where the solver puts them.
  Those of particle type 0 are under the same index, so where both have a parameter, a
  sensitivity to it reaches the one of the unit's own liquid.

## License

`src/ThermodynamicReaction.cpp` is compiled into, and built against the headers of, a
solver distributed under the GNU GPL v3. It is therefore GPL v3 itself and keeps that
project's copyright header, which must stay intact for the file to be redistributed.
