"""Shared QAOA angle optimiser (p = 1) used by the direct penalty QAOA and XY-QAOA.

Exact statevector expectation <H> of a parameterised circuit, minimised with a
coarse (gamma, beta) grid followed by COBYLA refinement.  `energies` is the
diagonal of the cost Hamiltonian over all 2^n basis states (Qiskit little-endian
order), so <H> = sum_z |<z|psi>|^2 E(z).

Used by:
    direct_penalty_qaoa.py   energies = f + P * penalty
    xy_qaoa_simulation.py    energies = f (objective only)
"""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize


def _expectation(qc, gamma, beta, g, b, energies) -> float:
    bound = qc.assign_parameters({gamma: g, beta: b})
    bound.remove_final_measurements()
    probs = np.abs(Statevector(bound).data) ** 2
    return float(probs @ energies)


def optimise_angles(qc, gamma, beta, energies, rng) -> tuple[float, float, float]:
    """Coarse grid over (γ, β), then COBYLA refinement; minimises <H>."""
    scale = 1.0 / max(1.0, float(np.abs(energies - energies.min()).max()))
    best = (None, None, np.inf)
    for g in np.linspace(0, 2 * np.pi, 24, endpoint=False) * scale * 4:
        for b in np.linspace(0, np.pi, 12, endpoint=False):
            v = _expectation(qc, gamma, beta, g, b, energies)
            if v < best[2]:
                best = (g, b, v)
    res = minimize(lambda t: _expectation(qc, gamma, beta, t[0], t[1], energies),
                   x0=[best[0], best[1]], method="COBYLA",
                   options={"maxiter": 200, "rhobeg": 0.1 * max(best[1], 0.1)})
    return float(res.x[0]), float(res.x[1]), float(res.fun)
