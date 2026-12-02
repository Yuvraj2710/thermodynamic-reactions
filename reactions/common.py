"""Pre-built components and equilibria for common buffers."""

from .core import Component, Solute, Solvent
from .equilibrium import pKa
from .reactions import ThermodynamicReaction

# ──────────────────────────────────────────────
# Common components
# ──────────────────────────────────────────────

water = Component("water", species=[Solvent("H2O", molar_mass=0.018015, density=1000.0)])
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


def acetic_acid_equilibria() -> list[ThermodynamicReaction]:
    """HAc <-> Ac- + H+, pKa = 4.756"""
    return [
        ThermodynamicReaction(
            "HAc <-> Ac- + H+",
            mode="equil",
            equilibrium_constant=pKa(4.756),
        ),
    ]


def phosphate_equilibria() -> list[ThermodynamicReaction]:
    """Three-step phosphoric acid dissociation.
    pKa1 = 2.148, pKa2 = 7.198, pKa3 = 12.35
    """
    return [
        ThermodynamicReaction(
            "H3PO4 <-> H2PO4- + H+",
            mode="equil",
            equilibrium_constant=pKa(2.148),
        ),
        ThermodynamicReaction(
            "H2PO4- <-> HPO4-2 + H+",
            mode="equil",
            equilibrium_constant=pKa(7.198),
        ),
        ThermodynamicReaction(
            "HPO4-2 <-> PO4-3 + H+",
            mode="equil",
            equilibrium_constant=pKa(12.35),
        ),
    ]


def citric_acid_equilibria() -> list[ThermodynamicReaction]:
    """Three-step citric acid dissociation.
    pKa1 = 3.128, pKa2 = 4.761, pKa3 = 6.396
    """
    return [
        ThermodynamicReaction(
            "H3Cit <-> H2Cit- + H+",
            mode="equil",
            equilibrium_constant=pKa(3.128),
        ),
        ThermodynamicReaction(
            "H2Cit- <-> HCit-2 + H+",
            mode="equil",
            equilibrium_constant=pKa(4.761),
        ),
        ThermodynamicReaction(
            "HCit-2 <-> Cit-3 + H+",
            mode="equil",
            equilibrium_constant=pKa(6.396),
        ),
    ]


def tris_equilibria() -> list[ThermodynamicReaction]:
    """TrisH+ <-> Tris + H+, pKa = 8.072, ΔH° = +47.45 kJ/mol"""
    return [
        ThermodynamicReaction(
            "TrisH+ <-> Tris + H+",
            mode="equil",
            equilibrium_constant=pKa(8.072, dH=47450.0),
        ),
    ]


def hepes_equilibria() -> list[ThermodynamicReaction]:
    """HEPESH <-> HEPES- + H+, pKa = 7.55"""
    return [
        ThermodynamicReaction(
            "HEPESH <-> HEPES- + H+",
            mode="equil",
            equilibrium_constant=pKa(7.55),
        ),
    ]


def mops_equilibria() -> list[ThermodynamicReaction]:
    """MOPSH <-> MOPS- + H+, pKa = 7.20"""
    return [
        ThermodynamicReaction(
            "MOPSH <-> MOPS- + H+",
            mode="equil",
            equilibrium_constant=pKa(7.20),
        ),
    ]
