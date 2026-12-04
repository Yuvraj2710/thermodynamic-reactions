"""Solution formulation: convert buffer recipes into solver inputs."""

from __future__ import annotations

from typing import Union

from .core import Component, Solvent


class Solution:
    """Converts a buffer recipe (solvents + solute concentrations) into
    c0 and prescribed dicts for the solver.

    Usage:
        ```python
        sol = Solution(water, solutes={"HAc": 100.0, "Ac-": 0.0, "H+": 1e-4, "OH-": 1e-10})
        solve_equilibrium(model, c0=sol.c0, prescribed=sol.prescribed)
        ```

    For mixed solvents:
        ```python
        sol = Solution({water: 0.9, methanol: 0.1}, solutes={...})
        ```

    Parameters:
        solvents: a single Component (pure solvent, volume fraction 1.0)
                  or dict mapping Component → volume fraction (must sum to 1.0)
        solutes: dict mapping species name → concentration [mol/m³]
    """

    def __init__(
        self,
        solvents: Union[Component, dict[Component, float]],
        solutes: dict[str, float],
    ):
        if isinstance(solvents, Component):
            solvents = {solvents: 1.0}

        total_vf = sum(solvents.values())
        if abs(total_vf - 1.0) > 1e-6:
            raise ValueError(f"Solvent volume fractions must sum to 1.0, got {total_vf}")

        self._solvents = solvents
        self._solutes = solutes

    @property
    def c0(self) -> dict[str, float]:
        """Initial concentration dict for all species."""
        c = dict(self._solutes)

        for comp, vf in self._solvents.items():
            for sp in comp.species:
                if isinstance(sp, Solvent):
                    c[sp.name] = sp.c_ref * vf
                else:
                    c[sp.name] = c.get(sp.name, 0.0)

        return c

    @property
    def prescribed(self) -> dict[str, float]:
        """Prescribed (fixed) species dict — solvents are held constant."""
        presc = {}
        for comp, vf in self._solvents.items():
            for sp in comp.species:
                if isinstance(sp, Solvent):
                    presc[sp.name] = sp.c_ref * vf
        return presc
