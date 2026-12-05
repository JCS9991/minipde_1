"""Condiciones de contorno.

Se usa la "forma de flujo": cada fila es el balance de energia de su celda de
control (multiplicado por la longitud de la celda), es decir, h en nodos
interiores y h/2 en los nodos frontera.

- Dirichlet en x = 0:  u_0 = u_left        (fila identidad)
- Robin en x = L:      -k u'(L) = h_c (u(L) - u_inf)

  Balance en la media celda [L - h/2, L]:

      -(k_{N-3/2}/h) u_{N-2} + (k_{N-3/2}/h + h_c) u_{N-1}
          = (h/2) q_{N-1} + h_c u_inf
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linear_solvers import TridiagonalSystem


@dataclass(frozen=True)
class Dirichlet:
    """Temperatura prescrita ``value`` [K] en la frontera."""

    value: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.value):
            raise ValueError("El valor de Dirichlet debe ser finito.")


@dataclass(frozen=True)
class Robin:
    """Condicion convectiva -k u' = h_c (u - u_inf) en la frontera derecha.

    h_c [W/(m^2 K)] >= 0 (h_c = 0 equivale a extremo aislado) y u_inf [K].
    """

    h_c: float
    u_inf: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.h_c) or self.h_c < 0:
            raise ValueError(f"h_c debe ser finito y >= 0 (h_c={self.h_c}).")
        if not np.isfinite(self.u_inf):
            raise ValueError("u_inf debe ser finito.")


def apply_left_dirichlet(system: TridiagonalSystem, bc: Dirichlet) -> None:
    """Fila 0: u_0 = value (identidad)."""
    system.diag[0] = 1.0
    system.upper[0] = 0.0
    system.rhs[0] = bc.value


def apply_right_robin(
    system: TridiagonalSystem,
    bc: Robin,
    k_last_interface: float,
    h: float,
    q_last: float,
) -> None:
    """Ultima fila: balance en media celda con la condicion de Robin.

    ``k_last_interface`` es k_{N-3/2}, la conductividad en la ultima interfaz.
    """
    system.lower[-1] = -k_last_interface / h
    system.diag[-1] = k_last_interface / h + bc.h_c
    system.rhs[-1] = 0.5 * h * q_last + bc.h_c * bc.u_inf
