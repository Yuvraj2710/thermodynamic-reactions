import numpy as np
import pytest

from reactions.core import C_STANDARD, Component, Solute, Solvent


def test_solute_reference_concentration():
    s = Solute("Na+", charge=+1)
    assert s.c_ref == C_STANDARD == 1000.0


def test_solvent_reference_concentration():
    w = Solvent("H2O", molar_mass=0.018015, density=1000.0)
    assert w.c_ref == pytest.approx(1000.0 / 0.018015)
    assert w.c_ref == pytest.approx(55509.3, rel=1e-4)


def test_component_auto_creates_solute():
    c = Component("H+", charge=+1)
    assert c.n_species == 1
    assert isinstance(c.species[0], Solute)
    assert c.species[0].name == "H+"
    assert c.species[0].charge == +1


def test_multi_species_component():
    phosphate = Component("phosphate", species=[
        Solute("H3PO4", charge=0),
        Solute("H2PO4-", charge=-1),
        Solute("HPO4-2", charge=-2),
        Solute("PO4-3", charge=-3),
    ])
    assert phosphate.n_species == 4
    assert phosphate.charges == [0, -1, -2, -3]
    np.testing.assert_allclose(phosphate.c_refs, np.full(4, 1000.0))
