"""Pre-built components and equilibria for common buffers.

Each buffer ionization takes its pKa, reaction enthalpy ΔrH° and reaction heat
capacity ΔrCp° at 298.15 K from Goldberg, Kishore and Lennen, "Thermodynamic
quantities for the ionization reactions of buffers", J. Phys. Chem. Ref. Data 31,
231 (2002), Section 8. Together they give K near ambient temperature, with the
enthalpy changing as ΔrH° + ΔrCp°·(T - 298.15 K), as in the paper's Eq. (12).
The paper's constants are on the molality scale; read here on the concentration
scale (mol/L), a pKa moves by 0.001 at 25 °C and by 0.005 at 50 °C.

Water carries its molar heat capacity at 25 °C, 75.33 J/(mol·K) (NIST Chemistry
WebBook, 0.1 MPa), for the energy balance, and its relative permittivity from 0
to 100 °C (Malmberg and Maryott, 1956), with which the Davies, Debye-Hückel
and SIT models follow the temperature of a solution in water. SIT_EPSILON has
the SIT interaction coefficients of the buffer ions with Na+, K+ and Cl-.
"""

from types import MappingProxyType

from .activity import water_relative_permittivity
from .core import Component, Solute, Solvent
from .equilibrium import pKa
from .reactions import ThermodynamicReaction

# ──────────────────────────────────────────────
# Common components
# ──────────────────────────────────────────────

water = Component("water", species=[
    Solvent("H2O", molar_mass=0.018015, density=1000.0, heat_capacity=75.33,
            relative_permittivity=water_relative_permittivity),
])
H_plus = Component("H+", charge=+1)
OH_minus = Component("OH-", charge=-1)

# Acetic acid
acetic_acid = Component("acetic_acid", species=[
    Solute("HAc", charge=0),
    Solute("Ac-", charge=-1),
])

# Phosphate (triprotic)
phosphate = Component("phosphate", species=[
    Solute("H3PO4", charge=0),
    Solute("H2PO4-", charge=-1),
    Solute("HPO4-2", charge=-2),
    Solute("PO4-3", charge=-3),
])

# Citric acid (triprotic)
citric_acid = Component("citric_acid", species=[
    Solute("H3Cit", charge=0),
    Solute("H2Cit-", charge=-1),
    Solute("HCit-2", charge=-2),
    Solute("Cit-3", charge=-3),
])

# Tris (Tris(hydroxymethyl)aminomethane)
tris = Component("tris", species=[
    Solute("TrisH+", charge=+1),
    Solute("Tris", charge=0),
])

# HEPES
hepes = Component("hepes", species=[
    Solute("HEPESH", charge=0),
    Solute("HEPES-", charge=-1),
])

# MOPS
mops = Component("mops", species=[
    Solute("MOPSH", charge=0),
    Solute("MOPS-", charge=-1),
])


# ──────────────────────────────────────────────
# SIT interaction coefficients
# ──────────────────────────────────────────────

SIT_EPSILON = MappingProxyType({
    ("H+", "Cl-"): 0.12,
    ("Na+", "Cl-"): 0.03, ("K+", "Cl-"): 0.00,
    ("Na+", "OH-"): 0.04, ("K+", "OH-"): 0.09,
    ("Na+", "Ac-"): 0.08, ("K+", "Ac-"): 0.09,
    ("Na+", "H2PO4-"): -0.08, ("K+", "H2PO4-"): -0.14,
    ("Na+", "HPO4-2"): -0.15, ("K+", "HPO4-2"): -0.10,
    ("Na+", "PO4-3"): -0.25, ("K+", "PO4-3"): -0.09,
    ("Na+", "H2Cit-"): -0.05, ("K+", "H2Cit-"): -0.04,
    ("Na+", "HCit-2"): -0.04, ("K+", "HCit-2"): -0.01,
    ("Na+", "Cit-3"): -0.076, ("K+", "Cit-3"): 0.02,
})
"""SIT interaction coefficients ε(i, k) [kg/mol] at 25 °C, for ActivityCoefficientSIT.

H+ with Cl-, and the anions of water, acetic acid, phosphate and citric acid
with Na+ and K+, from Tables B-6 and B-7 of the OECD NEA review "Second update
on the chemical thermodynamics of uranium, neptunium, plutonium, americium and
technetium" (NEA No. 7500, 2020). For the phosphates, and for Cit-3 with Na+,
the review fits a better ε that varies with I; these are its constants. It has
none for Tris, HEPES or MOPS, and a pair not listed counts as zero. Name the
salt ions "Na+", "K+" and "Cl-" for their pairs to apply.
"""


# ──────────────────────────────────────────────
# Equilibrium factories
# ──────────────────────────────────────────────

def autoionization() -> ThermodynamicReaction:
    """Water autoionization: H2O <-> H+ + OH-
    pKw = 14.00, ΔH° = +55.8 kJ/mol
    """
    return ThermodynamicReaction(
        "H2O <-> H+ + OH-",
        mode="equil",
        equilibrium_constant=pKa(14.00, dH=55800.0),
    )


def _ionization(equation: str, pk: float, dH: float, dCp: float) -> ThermodynamicReaction:
    """An ionization in equilibrium mode from its pKa, ΔrH° [J/mol] and ΔrCp° [J/(mol·K)]."""
    return ThermodynamicReaction(equation, mode="equil",
                                 equilibrium_constant=pKa(pk, dH=dH, dCp=dCp))


def acetic_acid_equilibria() -> list[ThermodynamicReaction]:
    """HAc <-> Ac- + H+: pKa 4.756, ΔH° -0.41 kJ/mol, ΔCp° -142 J/(mol·K)"""
    return [_ionization("HAc <-> Ac- + H+", 4.756, dH=-0.41e3, dCp=-142.0)]


def phosphate_equilibria() -> list[ThermodynamicReaction]:
    """Three-step phosphoric acid dissociation.

    pKa 2.148 / 7.198 / 12.35, ΔH° -8.0 / +3.6 / +16.0 kJ/mol and
    ΔCp° -141 / -230 / -242 J/(mol·K).
    """
    return [
        _ionization("H3PO4 <-> H2PO4- + H+", 2.148, dH=-8.0e3, dCp=-141.0),
        _ionization("H2PO4- <-> HPO4-2 + H+", 7.198, dH=3.6e3, dCp=-230.0),
        _ionization("HPO4-2 <-> PO4-3 + H+", 12.35, dH=16.0e3, dCp=-242.0),
    ]


def citric_acid_equilibria() -> list[ThermodynamicReaction]:
    """Three-step citric acid dissociation.

    pKa 3.128 / 4.761 / 6.396, ΔH° +4.07 / +2.23 / -3.38 kJ/mol and
    ΔCp° -131 / -178 / -254 J/(mol·K).
    """
    return [
        _ionization("H3Cit <-> H2Cit- + H+", 3.128, dH=4.07e3, dCp=-131.0),
        _ionization("H2Cit- <-> HCit-2 + H+", 4.761, dH=2.23e3, dCp=-178.0),
        _ionization("HCit-2 <-> Cit-3 + H+", 6.396, dH=-3.38e3, dCp=-254.0),
    ]


def tris_equilibria() -> list[ThermodynamicReaction]:
    """TrisH+ <-> Tris + H+: pKa 8.072, ΔH° +47.45 kJ/mol, ΔCp° -59 J/(mol·K)"""
    return [_ionization("TrisH+ <-> Tris + H+", 8.072, dH=47.45e3, dCp=-59.0)]


def hepes_equilibria() -> list[ThermodynamicReaction]:
    """HEPESH <-> HEPES- + H+: pKa 7.564, ΔH° +20.4 kJ/mol, ΔCp° +47 J/(mol·K)"""
    return [_ionization("HEPESH <-> HEPES- + H+", 7.564, dH=20.4e3, dCp=47.0)]


def mops_equilibria() -> list[ThermodynamicReaction]:
    """MOPSH <-> MOPS- + H+: pKa 7.184, ΔH° +21.1 kJ/mol, ΔCp° +25 J/(mol·K)"""
    return [_ionization("MOPSH <-> MOPS- + H+", 7.184, dH=21.1e3, dCp=25.0)]
