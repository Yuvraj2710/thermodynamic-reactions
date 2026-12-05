import numpy as np
import pytest

from reactions.equilibrium import (
    EquilibriumConstant,
    EquilibriumConstantCustom,
    EquilibriumConstantPolynomial,
    EquilibriumConstantTabulated,
    EquilibriumConstantVantHoff,
    EquilibriumConstantVantHoffCp,
    R,
    pKa,
)


def test_fixed_constant_is_temperature_independent():
    K = EquilibriumConstant(4.0)
    assert K.K(280.0) == 4.0
    assert K.K(350.0) == 4.0


def test_vant_hoff_matches_documented_values():
    # Documented: dH=-20 kJ/mol, dS=-50 J/(mol K) -> K(298.15)=7.80, K(320)=4.497
    K = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    assert K.K(298.15) == pytest.approx(7.80, rel=1e-3)
    assert K.K(320.0) == pytest.approx(4.497, rel=1e-3)


def test_vant_hoff_exothermic_decreases_with_temperature():
    K = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    assert K.K(350.0) < K.K(300.0)


def test_vant_hoff_endothermic_increases_with_temperature():
    K = EquilibriumConstantVantHoff(dH=+20e3, dS=+50.0)
    assert K.K(350.0) > K.K(300.0)


def test_kirchhoff_reduces_to_vant_hoff_at_reference():
    plain = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0, T_ref=298.15)
    with_cp = EquilibriumConstantVantHoffCp(dH=-20e3, dS=-50.0, dCp=200.0, T_ref=298.15)
    assert with_cp.K(298.15) == pytest.approx(plain.K(298.15), rel=1e-12)


def test_kirchhoff_diverges_away_from_reference():
    plain = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0, T_ref=298.15)
    with_cp = EquilibriumConstantVantHoffCp(dH=-20e3, dS=-50.0, dCp=200.0, T_ref=298.15)
    assert with_cp.K(350.0) != pytest.approx(plain.K(350.0), rel=1e-6)


def test_custom_callable():
    K = EquilibriumConstantCustom(lambda T: 2.5 * np.exp(-1500.0 / T))
    assert K.K(298.15) == pytest.approx(2.5 * np.exp(-1500.0 / 298.15))


def test_tabulated_interpolation():
    K = EquilibriumConstantTabulated(
        T_data=[280.0, 298.15, 320.0, 350.0],
        K_data=[5.2, 4.0, 2.8, 1.7],
    )
    assert K.K(298.15) == pytest.approx(4.0)
    # midpoint of 298.15..320 should fall between the bracketing values
    mid = K.K(309.0)
    assert 2.8 < mid < 4.0


def test_tabulated_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        EquilibriumConstantTabulated(T_data=[280.0, 300.0], K_data=[1.0])


def test_polynomial_ascending_order():
    # ln K = 1.0 + 0.0*T  =>  K = e
    K = EquilibriumConstantPolynomial([1.0, 0.0])
    assert K.K(298.15) == pytest.approx(np.e)


def test_pka_without_enthalpy_is_fixed():
    K = pKa(4.756)
    assert isinstance(K, EquilibriumConstant)
    assert K.K(298.15) == pytest.approx(10.0**-4.756)
    assert K.K(350.0) == pytest.approx(10.0**-4.756)


def test_pka_with_enthalpy_reproduces_value_at_reference():
    K = pKa(14.00, dH=55800.0)
    assert isinstance(K, EquilibriumConstantVantHoff)
    assert K.K(298.15) == pytest.approx(10.0**-14.00, rel=1e-9)


def test_pka_with_enthalpy_shifts_with_temperature():
    K = pKa(14.00, dH=55800.0)
    # endothermic autoionization: Kw rises with temperature
    assert K.K(323.15) > K.K(298.15)


@pytest.mark.parametrize("T_ref", [298.15, 310.15])
def test_pka_with_heat_capacity_holds_all_three_at_the_reference(T_ref):
    K = pKa(7.198, dH=3.6e3, T_ref=T_ref, dCp=-230.0)
    assert isinstance(K, EquilibriumConstantVantHoffCp)
    assert K.K(T_ref) == pytest.approx(10.0**-7.198, rel=1e-9)
    assert K.reaction_enthalpy(T_ref) == pytest.approx(3.6e3)
    assert K.reaction_heat_capacity(T_ref) == pytest.approx(-230.0)


def test_pka_heat_capacity_changes_the_enthalpy_with_temperature():
    # ΔH(T) = ΔH + ΔCp (T - T_ref): 25 K above the reference, 3.6 - 5.75 kJ/mol
    K = pKa(7.198, dH=3.6e3, dCp=-230.0)
    assert K.reaction_enthalpy(323.15) == pytest.approx(-2.15e3)
    assert K.reaction_enthalpy(323.15) == pytest.approx(R * 323.15**2 * K.dlnK_dT(323.15))


def test_pka_heat_capacity_needs_an_enthalpy():
    with pytest.raises(ValueError, match="dCp needs dH"):
        pKa(7.0, dCp=-100.0)


def test_tris_pka_temperature_slope():
    # Tris: pKa 8.072, dH +47.45 kJ/mol -> about -0.028 pKa units per K
    K = pKa(8.072, dH=47450.0)
    pka_298 = -np.log10(K.K(298.15))
    pka_299 = -np.log10(K.K(299.15))
    assert (pka_299 - pka_298) == pytest.approx(-0.028, abs=2e-3)
