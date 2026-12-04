"""Reaction string parser and stoichiometric matrix construction."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# Longest first, so that '<->' is never read as a '->' with a stray '<'.
_ARROW = re.compile(r"(<==>|<=>|<->|->)")
ONE_WAY = "->"


@dataclass
class ParsedReaction:
    """Result of parsing a reaction string."""

    species_names: list[str]
    stoichiometry: np.ndarray
    exponents_fwd: np.ndarray
    exponents_bwd: np.ndarray
    reversible: bool = True


def parse_reaction(reaction_str: str, species_order: list[str] | None = None) -> ParsedReaction:
    """Parse a reaction string into stoichiometric coefficients and exponents.

    Supports formats:
        ```
        "A + 2B <-> C + D"        reversible ('<=>' and '<==>' also accepted)
        "H3PO4 <-> H2PO4- + H+"
        "S -> P"                  one-way: no backward term
        ```

    Returns stoichiometry (negative for reactants, positive for products),
    forward exponents (|ν| for reactants), and backward exponents (|ν| for
    products, all zero for a one-way reaction).
    """
    parts = _ARROW.split(reaction_str)
    if len(parts) != 3:
        raise ValueError(
            f"Expected exactly one reaction arrow ('<->' for reversible, '->' for "
            f"one-way) in reaction: {reaction_str!r}"
        )
    left, arrow, right = parts
    reversible = arrow != ONE_WAY

    reactants = _parse_side(left.strip())
    products = _parse_side(right.strip())

    if species_order is None:
        seen: dict[str, None] = {}
        for name, _ in reactants + products:
            seen.setdefault(name, None)
        species_order = list(seen)

    name_to_idx = {name: i for i, name in enumerate(species_order)}
    n = len(species_order)

    stoich = np.zeros(n, dtype=float)
    e_fwd = np.zeros(n, dtype=float)
    e_bwd = np.zeros(n, dtype=float)

    for name, coeff in reactants:
        if name not in name_to_idx:
            raise ValueError(f"Species {name!r} not in species order")
        idx = name_to_idx[name]
        stoich[idx] -= coeff
        e_fwd[idx] = coeff

    for name, coeff in products:
        if name not in name_to_idx:
            raise ValueError(f"Species {name!r} not in species order")
        idx = name_to_idx[name]
        stoich[idx] += coeff
        if reversible:
            e_bwd[idx] = coeff

    return ParsedReaction(
        species_names=species_order,
        stoichiometry=stoich,
        exponents_fwd=e_fwd,
        exponents_bwd=e_bwd,
        reversible=reversible,
    )


def build_stoichiometry_matrix(
    reactions: list[str],
    species_order: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Build the stoichiometric matrix S and exponent arrays for multiple reactions.

    Returns:
        - species_names: ordered list of species
        - S: (n_species, n_reactions) stoichiometric matrix
        - E_fwd: (n_species, n_reactions) forward exponent matrix
        - E_bwd: (n_species, n_reactions) backward exponent matrix
    """
    if species_order is None:
        seen: dict[str, None] = {}
        for rxn_str in reactions:
            parsed = parse_reaction(rxn_str)
            for name in parsed.species_names:
                seen.setdefault(name, None)
        species_order = list(seen)

    n_species = len(species_order)
    n_reactions = len(reactions)

    S = np.zeros((n_species, n_reactions), dtype=float)
    E_fwd = np.zeros((n_species, n_reactions), dtype=float)
    E_bwd = np.zeros((n_species, n_reactions), dtype=float)

    for j, rxn_str in enumerate(reactions):
        parsed = parse_reaction(rxn_str, species_order)
        S[:, j] = parsed.stoichiometry
        E_fwd[:, j] = parsed.exponents_fwd
        E_bwd[:, j] = parsed.exponents_bwd

    return species_order, S, E_fwd, E_bwd


def _parse_side(side: str) -> list[tuple[str, float]]:
    """Parse one side of a reaction into (species_name, coefficient) pairs."""
    terms = []
    # A '+' only separates terms when whitespace precedes it; a '+' bound
    # directly to the preceding text is an ion charge (H+, Na+, NH4+).
    for term in re.split(r"(?<=\s)\+", side):
        term = term.strip()
        if not term:
            continue
        match = re.match(r"^(\d+\.?\d*)\s*(.+)$", term)
        if match:
            coeff = float(match.group(1))
            name = match.group(2).strip()
        else:
            coeff = 1.0
            name = term
        terms.append((name, coeff))
    return terms
