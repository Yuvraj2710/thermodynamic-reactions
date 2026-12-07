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

## Installing into a solver checkout

```sh
SOLVER=/path/to/solver-checkout

cp src/ThermodynamicReaction.cpp "$SOLVER/src/libcadet/model/reaction/"
git -C "$SOLVER" apply "$PWD/register-thermodynamic-reaction.patch"

cmake --build "$SOLVER/build" --target cadet-cli
```

The patch makes the two registration edits the solver requires for any new reaction model:

| File | Change |
|------|--------|
| `src/libcadet/CMakeLists.txt` | adds the source to `LIBCADET_REACTIONMODEL_SOURCES` |
| `src/libcadet/ReactionModelFactory.cpp` | declares and calls `registerThermodynamicReaction()` |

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
| `THERMO_STOICHIOMETRY` | `n_comp * n_reac` | required | stoichiometric matrix, row-major, one row per component |
| `THERMO_KFWD` | `n_reac` | required | forward rate constant |
| `THERMO_KEQ` | `n_reac` | required | equilibrium constant, must be positive |
| `THERMO_EXPONENTS_FWD` | `n_comp * n_reac` | elementary | forward activity exponents |
| `THERMO_EXPONENTS_BWD` | `n_comp * n_reac` | elementary | backward activity exponents |
| `THERMO_CHARGE` | `n_comp` | `0` | charge number, used for ionic strength |
| `THERMO_CREF` | `n_comp` | `1000` | reference concentration [mol/m^3], must be positive |
| `THERMO_ACTIVITY_MODEL` | string | `IDEAL` | `IDEAL`, `DEBYE_HUECKEL`, `DAVIES` or `SIT` |
| `THERMO_DH_A` | scalar | `0.509` | Debye-Hückel `A` [L^0.5/mol^0.5] |
| `THERMO_DH_B` | scalar | `3.28e9` | Debye-Hückel `B` [1/m], `DEBYE_HUECKEL` only |
| `THERMO_DH_A_ION` | scalar | `3.0e-10` | ion diameter [m], `DEBYE_HUECKEL` only |
| `THERMO_SIT_EPSILON` | `n_comp * n_comp` | required with `SIT` | interaction coefficients `eps` [kg/mol], symmetric, row-major |
| `THERMO_SIT_BA` | scalar | `1.5` | `B * a` of the SIT Debye-Hückel term [kg^0.5/mol^0.5], `SIT` only |
| `THERMO_IONIC_STRENGTH_BG` | scalar | `0` | background ionic strength [mol/m^3] |
| `THERMO_TEMPERATURE` | scalar | `298.15` | operating temperature [K], reported only |
| `IS_KINETIC` | `n_reac` | `1` | `0` makes the reaction a rapid-equilibrium constraint |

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

With `IS_KINETIC = 0` the reaction becomes an algebraic constraint and the solver's
conserved moiety reformulation takes over; `THERMO_KFWD` then cancels out of the constraint
and any positive value gives the same answer.

### Where rapid equilibrium works

The reformulation has to be implemented by the hosting unit operation, so `IS_KINETIC = 0`
is not available everywhere:

| Unit operation | Rapid equilibrium |
|----------------|-------------------|
| `CSTR` | yes; consistent initialisation equilibrates `INIT_C` itself |
| `COLUMN_MODEL_1D`, FV with `FV_ARROW_HEAD_OPTIMIZATION = 0` | yes, but `INIT_C` must already be at equilibrium |
| `COLUMN_MODEL_1D`, DG | yes, but `INIT_C` must already be at equilibrium |
| other column models | rejected at setup |

With FV and the arrow-head optimisation left on, `COLUMN_MODEL_1D` is routed to an older
column class that rejects the reaction, so the switch has to be set explicitly. DG needs no
switch: `SPATIAL_METHOD = "DG"` with `POLYDEG` and `NELEM` in the `discretization` group.

In the column, an `INIT_C` off equilibrium makes the integrator fail at `t = 0` with either
discretisation, even with full consistent initialisation; the CSTR recovers from the same
state. The feed is not affected and may be off equilibrium, since the column equilibrates
what flows in. Compute `INIT_C` with `reactions.solve_equilibrium`, as
[`examples/column_salt_gradient.py`](../examples/column_salt_gradient.py) does. That
example runs with FV (100 cells) or, given `--method DG`, with DG (degree 4 on 20
elements); both take about a second and differ by about 2e-5 in p[H].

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
  differentiation on a monovalent and a higher-order multivalent reaction, and with `SIT`
  on a reaction whose product ions interact.
- Reactions are evaluated in the liquid phase. The combined liquid/solid entry points are
  present but inert, so the model is used as `liquid_reaction_XXX`.

## License

`src/ThermodynamicReaction.cpp` is compiled into, and built against the headers of, a
solver distributed under the GNU GPL v3. It is therefore GPL v3 itself and keeps that
project's copyright header, which must stay intact for the file to be redistributed.
