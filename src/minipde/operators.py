"""Operador de difusion conservativo -(k u')' por balance de flujos.

Fila interior i (forma de flujo, multiplicada por h):

    -(k_{i-1/2}/h) u_{i-1} + ((k_{i-1/2} + k_{i+1/2})/h) u_i - (k_{i+1/2}/h) u_{i+1} = h q_i
"""

from __future__ import annotations

import numpy as np

from .linear_solvers import TridiagonalSystem
from .mesh import Mesh1D


def interface_conductivity(k_nodes: np.ndarray, kind: str = "arithmetic") -> np.ndarray:
    """Conductividad en las interfaces k_{i+1/2} (longitud N-1) a partir de k_i.

    - ``arithmetic``: (k_i + k_{i+1}) / 2
    - ``harmonic``:   2 k_i k_{i+1} / (k_i + k_{i+1})  (resistencias en serie)
    """
    k = np.asarray(k_nodes, dtype=float)
    if not np.all(np.isfinite(k)) or np.any(k <= 0):
        raise ValueError("k debe ser finita y estrictamente positiva en todos los nodos.")
    if kind == "arithmetic":
        return 0.5 * (k[:-1] + k[1:])
    if kind == "harmonic":
        return 2.0 * k[:-1] * k[1:] / (k[:-1] + k[1:])
    raise ValueError(f"Media de interfaz desconocida '{kind}' (usa 'arithmetic' o 'harmonic').")


def assemble_interior(
    mesh: Mesh1D,
    k_interface: np.ndarray,
    q_nodes: np.ndarray,
) -> TridiagonalSystem:
    """Rellena las filas interiores 1..N-2; las filas 0 y N-1 las completan las BC."""
    n, h = mesh.n, mesh.h
    if k_interface.size != n - 1:
        raise ValueError(f"k_interface tiene {k_interface.size} valores y se esperaban {n - 1}.")
    if q_nodes.size != n:
        raise ValueError(f"q tiene {q_nodes.size} valores y se esperaban {n}.")

    system = TridiagonalSystem.zeros(n)
    system.lower[:-1] = -k_interface[:-1] / h
    system.diag[1:-1] = (k_interface[:-1] + k_interface[1:]) / h
    system.upper[1:] = -k_interface[1:] / h
    system.rhs[1:-1] = h * q_nodes[1:-1]
    return system
