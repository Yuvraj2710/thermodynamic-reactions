import numpy as np
import pytest

from reactions import common
from reactions.activity import ActivityCoefficientDavies, ActivityCoefficientIdeal
from reactions.core import Component, Solvent
from reactions.equilibrium import R
from reactions.formulation import Solution
from reactions.ionic_strength import IonicStrengthFixed
from reactions.reactions import ReactionModel
from reactions.solver import solve_equilibrium


# ── component definitions ─────────────────────────────────────

def test_water_reference_concentration():
    h2o = common.water.species[0]
    assert h2o.c_ref == pytest.approx(55509.3, rel=1e-4)


# Table 2 of Malmberg and Maryott, J. Res. Natl. Bur. Stand. 56, 1 (1956): the
# relative permittivity of water from their Eq. (5), against temperature [°C].
WATER_PERMITTIVITY = {0: 87.740, 5: 85.763, 10: 83.832, 20: 80.103, 25: 78.304, 30: 76.546,
                      40: 73.151, 50: 69.910, 60: 66.815, 70: 63.857, 80: 61.027, 90: 58.319,
                      100: 55.720}


def test_water_permittivity_follows_its_source():
    # The coefficients of Eq. (5), as printed, give the table to 0.003. The
    # equation itself fits the measurements within 0.01.
    permittivity = common.water.species[0].relative_permittivity
    for t, value in WATER_PERMITTIVITY.items():
        assert permittivity(273.15 + t) == pytest.approx(value, abs=3e-3)


def test_water_has_its_heat_capacity():
    # 75.33 J/(mol·K) at 25 °C and 0.1 MPa (NIST Chemistry WebBook): pure water
    # holds 4.18 MJ/(m³·K) for the energy balance.
    h2o = common.water.species[0]
    model = ReactionModel([common.water], [])
    assert h2o.heat_capacity == pytest.approx(75.33)
    assert model.volumetric_heat_capacity([h2o.c_ref]) == pytest.approx(4.18e6, rel=1e-3)


def test_phosphate_has_four_protonation_forms():
    assert common.phosphate.n_species == 4
    assert common.phosphate.charges == [0, -1, -2, -3]


def test_tris_forms_and_charges():
    assert [s.name for s in common.tris.species] == ["TrisH+", "Tris"]
    assert common.tris.charges == [+1, 0]


def test_sit_coefficients_pair_ions_of_unlike_charge_by_their_names_here():
    # A misspelt name would be skipped without a word, so every name must be a
    # species of this module or one of the salt ions; and SIT pairs a cation
    # with an anion.
    charges = {sp.name: sp.charge for comp in (common.H_plus, common.OH_minus, common.acetic_acid,
                                               common.phosphate, common.citric_acid)
               for sp in comp.species}
    charges.update({"Na+": +1, "K+": +1, "Cl-": -1})
    for name_i, name_k in common.SIT_EPSILON:
        assert charges[name_i] * charges[name_k] < 0


# ── published ionization data ─────────────────────────────────

# Goldberg, Kishore & Lennen, J. Phys. Chem. Ref. Data 31, 231 (2002), Section 8:
# pK, ΔrH° [kJ/mol] and ΔrCp° [J/(K mol)] of each ionization at 298.15 K.
GOLDBERG = [
    (common.acetic_acid_equilibria, [(4.756, -0.41, -142.0)]),
    (common.phosphate_equilibria, [(2.148, -8.0, -141.0), (7.198, 3.6, -230.0),
                                   (12.35, 16.0, -242.0)]),
    (common.citric_acid_equilibria, [(3.128, 4.07, -131.0), (4.761, 2.23, -178.0),
                                     (6.396, -3.38, -254.0)]),
    (common.tris_equilibria, [(8.072, 47.45, -59.0)]),
    (common.hepes_equilibria, [(7.564, 20.4, 47.0)]),
    (common.mops_equilibria, [(7.184, 21.1, 25.0)]),
]


@pytest.mark.parametrize("factory,published", GOLDBERG)
def test_published_ionization_data_at_25_c(factory, published):
    reactions = factory()
    assert len(reactions) == len(published)
    for rxn, (pk, dH, dCp) in zip(reactions, published):
        assert -np.log10(rxn._K.K(298.15)) == pytest.approx(pk, abs=1e-6)
        assert rxn.reaction_enthalpy(298.15) == pytest.approx(1e3 * dH)
        assert rxn.reaction_heat_capacity(298.15) == pytest.approx(dCp)


@pytest.mark.parametrize("T", [273.15, 310.15, 323.15])
@pytest.mark.parametrize("factory,published", GOLDBERG)
def test_pk_away_from_25_c_follows_equation_12_of_the_source(factory, published, T):
    # R ln K = -ΔG°/Tr + ΔH°(1/Tr - 1/T) + ΔCp°(Tr/T - 1 + ln(T/Tr)), with ΔG° = R Tr ln(10) pK
    Tr = 298.15
    for rxn, (pk, dH, dCp) in zip(factory(), published):
        ln_K = (-R * np.log(10.0) * pk + 1e3 * dH * (1.0 / Tr - 1.0 / T)
                + dCp * (Tr / T - 1.0 + np.log(T / Tr))) / R
        assert np.log(rxn._K.K(T)) == pytest.approx(ln_K, rel=1e-10)


def test_phosphate_pka2_is_lowest_where_its_enthalpy_changes_sign():
    # ΔH° = 3.6 kJ/mol - 230 J/(K mol) (T - 298.15 K) is zero at 313.8 K, about 41 °C:
    # the second pKa falls with temperature up to there and rises beyond.
    step = common.phosphate_equilibria()[1]
    T = np.linspace(273.15, 353.15, 801)
    pk = -np.log10([step._K.K(t) for t in T])
    assert T[np.argmin(pk)] == pytest.approx(298.15 + 3.6e3 / 230.0, abs=0.1)


def test_autoionization_pkw_and_enthalpy():
    rxn = common.autoionization()
    assert -np.log10(rxn._K.K(298.15)) == pytest.approx(14.00, abs=1e-6)
    # endothermic: Kw rises with temperature
    assert rxn._K.K(323.15) > rxn._K.K(298.15)


def test_all_equilibria_are_in_equilibrium_mode():
    for factory in (common.acetic_acid_equilibria, common.phosphate_equilibria,
                    common.citric_acid_equilibria, common.tris_equilibria,
                    common.hepes_equilibria, common.mops_equilibria):
        for rxn in factory():
            assert rxn.mode == "equil"


# ── speciation ────────────────────────────────────────────────

def _acetate_model(activity_coefficient=None, ionic_strength=None):
    return ReactionModel(
        [common.acetic_acid, common.H_plus],
        common.acetic_acid_equilibria(),
        ionic_strength=ionic_strength or IonicStrengthFixed(0.0),
        activity_coefficient=activity_coefficient or ActivityCoefficientIdeal(),
    )


def test_henderson_hasselbalch_at_the_pka():
    # At pH = pKa the conjugate base and acid are equally abundant
    model = _acetate_model()
    result = solve_equilibrium(
        model,
        c0={"HAc": 50.0, "Ac-": 50.0},
        prescribed={"H+": 10.0**-4.756 * 1000.0},
    )
    assert result["Ac-"] / result["HAc"] == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("pH", [3.756, 4.756, 5.756, 6.756])
def test_henderson_hasselbalch_across_ph(pH):
    # [A-]/[HA] = 10^(pH - pKa)
    model = _acetate_model()
    result = solve_equilibrium(
        model,
        c0={"HAc": 50.0, "Ac-": 50.0},
        prescribed={"H+": 10.0**-pH * 1000.0},
    )
    expected = 10.0 ** (pH - 4.756)
    assert result["Ac-"] / result["HAc"] == pytest.approx(expected, rel=1e-5)


def test_acetate_speciation_conserves_total_buffer():
    model = _acetate_model()
    result = solve_equilibrium(
        model,
        c0={"HAc": 80.0, "Ac-": 20.0},
        prescribed={"H+": 10.0**-5.0 * 1000.0},
    )
    assert result["HAc"] + result["Ac-"] == pytest.approx(100.0, rel=1e-6)


def test_phosphate_second_dissociation_dominates_near_neutral_ph():
    # At pH 7.198 (pKa2) the H2PO4-/HPO4-2 pair is balanced
    model = ReactionModel(
        [common.phosphate, common.H_plus],
        common.phosphate_equilibria(),
        ionic_strength=IonicStrengthFixed(0.0),
    )
    result = solve_equilibrium(
        model,
        c0={"H3PO4": 1e-6, "H2PO4-": 50.0, "HPO4-2": 50.0, "PO4-3": 1e-6},
        prescribed={"H+": 10.0**-7.198 * 1000.0},
    )
    assert result["HPO4-2"] / result["H2PO4-"] == pytest.approx(1.0, rel=1e-4)
    # the fully protonated and fully deprotonated forms are negligible here
    assert result["H3PO4"] < result["H2PO4-"] * 1e-3
    assert result["PO4-3"] < result["HPO4-2"] * 1e-3


def test_phosphate_cascade_conserves_total_phosphate():
    model = ReactionModel(
        [common.phosphate, common.H_plus],
        common.phosphate_equilibria(),
        ionic_strength=IonicStrengthFixed(0.0),
    )
    c0 = {"H3PO4": 10.0, "H2PO4-": 30.0, "HPO4-2": 30.0, "PO4-3": 10.0}
    result = solve_equilibrium(model, c0=c0, prescribed={"H+": 10.0**-7.0 * 1000.0})
    total = sum(result[n] for n in ("H3PO4", "H2PO4-", "HPO4-2", "PO4-3"))
    assert total == pytest.approx(sum(c0.values()), rel=1e-6)


@pytest.mark.parametrize("step, pka, expected", [
    (1, 2.148, 1.910),
    (2, 7.198, 6.721),
    (3, 12.35, 11.635),
])
def test_documented_phosphate_apparent_pka_shifts(step, pka, expected):
    # Documented Davies shifts at I = 150 mol/m3 are -0.24, -0.48 and -0.72.
    # Holding H+ at a step's pKa pushes the far species of the cascade down to
    # around 1e-13 mol/m3 for steps 1 and 3, which the solver has to resolve to
    # read the acid/base ratio correctly.
    names = ["H3PO4", "H2PO4-", "HPO4-2", "PO4-3"]
    acid, base = names[step - 1], names[step]
    model = ReactionModel(
        [common.phosphate, common.H_plus],
        common.phosphate_equilibria(),
        ionic_strength=IonicStrengthFixed(150.0),
        activity_coefficient=ActivityCoefficientDavies(),
    )
    c_h = 10.0 ** -pka * 1000.0
    c0 = {name: 1e-9 for name in names}
    c0.update({acid: 50.0, base: 50.0, "H+": c_h})

    result = solve_equilibrium(model, c0=c0, prescribed={"H+": c_h})

    apparent = pka - np.log10(result[base] / result[acid])
    assert apparent == pytest.approx(expected, abs=1e-3)


def test_ph_stat_with_water_autoionization():
    # The pH-stat pattern: H+ held fixed leaves OH- to the water equilibrium
    # alone. Holding H+ must not cost the autoionization its equation, or the
    # solver has nothing to determine OH- with.
    model = ReactionModel(
        [common.acetic_acid, common.H_plus, common.OH_minus, common.water],
        [*common.acetic_acid_equilibria(), common.autoionization()],
    )
    c_h = 10.0 ** -6.0 * 1000.0
    water = common.water.species[0].c_ref

    result = solve_equilibrium(
        model,
        c0={"HAc": 50.0, "Ac-": 50.0, "OH-": 1e-4, "H2O": water},
        prescribed={"H+": c_h},
    )

    # Ideal activities with a_H2O ~ 1: a_OH = Kw / a_H, so c_OH = 1e-5 mol/m3
    assert result["OH-"] == pytest.approx(1e-5, rel=1e-6)
    assert result["Ac-"] / result["HAc"] == pytest.approx(10.0 ** (6.0 - 4.756), rel=1e-6)


def test_davies_shifts_acetate_pka_downward():
    ideal = _acetate_model()
    nonideal = _acetate_model(
        activity_coefficient=ActivityCoefficientDavies(),
        ionic_strength=IonicStrengthFixed(150.0),
    )
    c0 = {"HAc": 50.0, "Ac-": 50.0}
    presc = {"H+": 10.0**-4.756 * 1000.0}
    r_ideal = solve_equilibrium(ideal, c0=c0, prescribed=presc)
    r_nonideal = solve_equilibrium(nonideal, c0=c0, prescribed=presc)
    # non-ideality favours the charged form at a given pH
    assert r_nonideal["Ac-"] / r_nonideal["HAc"] > r_ideal["Ac-"] / r_ideal["HAc"]


def test_tris_pka_shifts_with_temperature_not_ionic_strength():
    # Tris: delta z^2 = z_Tris^2 + z_H^2 - z_TrisH^2 = 0 + 1 - 1 = 0,
    # so Davies cancels and only the van't Hoff term moves the pKa.
    davies = ActivityCoefficientDavies()
    model = ReactionModel(
        [common.tris, common.H_plus],
        common.tris_equilibria(),
        ionic_strength=IonicStrengthFixed(150.0),
        activity_coefficient=davies,
    )
    c0 = {"TrisH+": 50.0, "Tris": 50.0}
    at_pka = solve_equilibrium(
        model, c0=c0, prescribed={"H+": 10.0**-8.072 * 1000.0}, T=298.15
    )
    assert at_pka["Tris"] / at_pka["TrisH+"] == pytest.approx(1.0, abs=5e-3)


# ── formulation ───────────────────────────────────────────────

def test_solution_sets_solvent_concentration():
    sol = Solution(common.water, solutes={"HAc": 100.0, "Ac-": 0.0})
    assert sol.c0["H2O"] == pytest.approx(common.water.species[0].c_ref)
    assert sol.c0["HAc"] == 100.0


def test_solution_prescribes_only_the_solvent():
    sol = Solution(common.water, solutes={"HAc": 100.0, "H+": 1e-4})
    assert set(sol.prescribed) == {"H2O"}


def test_mixed_solvent_volume_fractions():
    methanol = Component("methanol", species=[
        Solvent("MeOH", molar_mass=0.03204, density=792.0),
    ])
    sol = Solution({common.water: 0.9, methanol: 0.1}, solutes={})
    assert sol.c0["H2O"] == pytest.approx(common.water.species[0].c_ref * 0.9)
    assert sol.c0["MeOH"] == pytest.approx(792.0 / 0.03204 * 0.1)


def test_volume_fractions_must_sum_to_one():
    methanol = Component("methanol", species=[
        Solvent("MeOH", molar_mass=0.03204, density=792.0),
    ])
    with pytest.raises(ValueError, match="sum to 1.0"):
        Solution({common.water: 0.5, methanol: 0.1}, solutes={})
