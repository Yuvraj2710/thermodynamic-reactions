import numpy as np
import pytest

from reactions.rate_constants import (
    R,
    RateConstantArrhenius,
    RateConstantFixed,
    RateConstantPolynomial,
    RateConstantTabulated,
)


def test_fixed_is_temperature_independent():
    k = RateConstantFixed(2000.0)
    assert k.kf(280.0) == 2000.0
    assert k.kf(350.0) == 2000.0


def test_arrhenius_formula():
    k = RateConstantArrhenius(A=1e10, Ea=40e3)
    expected = 1e10 * np.exp(-40e3 / (R * 298.15))
    assert k.kf(298.15) == pytest.approx(expected)


def test_arrhenius_increases_with_temperature():
    k = RateConstantArrhenius(A=1e10, Ea=40e3)
    assert k.kf(350.0) > k.kf(300.0)


def test_arrhenius_zero_activation_energy_is_flat():
    k = RateConstantArrhenius(A=5.0, Ea=0.0)
    assert k.kf(280.0) == pytest.approx(5.0)
    assert k.kf(350.0) == pytest.approx(5.0)


def test_polynomial_ascending_order():
    k = RateConstantPolynomial([2.0, 0.0])
    assert k.kf(298.15) == pytest.approx(np.exp(2.0))


def test_tabulated_interpolation():
    k = RateConstantTabulated(T_data=[290.0, 300.0], kf_data=[100.0, 200.0])
    assert k.kf(290.0) == pytest.approx(100.0)
    assert k.kf(295.0) == pytest.approx(150.0)
    assert k.kf(300.0) == pytest.approx(200.0)


def test_tabulated_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        RateConstantTabulated(T_data=[290.0, 300.0], kf_data=[100.0])
