"""Sistemas tridiagonales y su resolucion.

Un sistema tridiagonal A u = b se guarda por diagonales:

    lower[i-1] = A[i, i-1]   (i = 1, ..., n-1)
    diag[i]    = A[i, i]     (i = 0, ..., n-1)
    upper[i]   = A[i, i+1]   (i = 0, ..., n-2)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass
class TridiagonalSystem:
    lower: np.ndarray
    diag: np.ndarray
    upper: np.ndarray
    rhs: np.ndarray

    def __post_init__(self) -> None:
        n = self.diag.size
        if n < 2:
            raise ValueError("El sistema necesita al menos 2 ecuaciones.")
        if self.lower.size != n - 1 or self.upper.size != n - 1 or self.rhs.size != n:
            raise ValueError(
                "Tamanos incoherentes: "
                f"lower={self.lower.size}, diag={n}, upper={self.upper.size}, rhs={self.rhs.size}."
            )

    @classmethod
    def zeros(cls, n: int) -> "TridiagonalSystem":
        return cls(np.zeros(n - 1), np.zeros(n), np.zeros(n - 1), np.zeros(n))

    @property
    def n(self) -> int:
        return self.diag.size

    def matvec(self, u: np.ndarray) -> np.ndarray:
        """Producto A @ u sin construir la matriz densa."""
        u = np.asarray(u, dtype=float)
        if u.size != self.n:
            raise ValueError(f"u tiene {u.size} componentes y el sistema {self.n}.")
        out = self.diag * u
        out[1:] += self.lower * u[:-1]
        out[:-1] += self.upper * u[1:]
        return out

    def to_dense(self) -> np.ndarray:
        """Matriz densa (solo para tests y N pequenos)."""
        return np.diag(self.diag) + np.diag(self.lower, -1) + np.diag(self.upper, 1)

    def to_banded(self) -> np.ndarray:
        """Formato (3, n) que espera ``scipy.linalg.solve_banded((1, 1), ...)``."""
        ab = np.zeros((3, self.n))
        ab[0, 1:] = self.upper
        ab[1, :] = self.diag
        ab[2, :-1] = self.lower
        return ab


def residual_norm(system: TridiagonalSystem, u: np.ndarray, ord: float = np.inf) -> float:
    """Norma de A u - b (por defecto, norma infinito)."""
    return float(np.linalg.norm(system.matvec(u) - system.rhs, ord=ord))


def solve_thomas(system: TridiagonalSystem) -> np.ndarray:
    """Algoritmo de Thomas (eliminacion gaussiana sin pivotado), O(n).

    Es estable cuando la matriz es diagonalmente dominante, como ocurre con
    k > 0 y h_c >= 0 en este problema.
    """
    n = system.n
    lower, diag, upper, rhs = system.lower, system.diag, system.upper, system.rhs
    c = np.empty(n - 1)
    d = np.empty(n)

    if diag[0] == 0.0:
        raise np.linalg.LinAlgError("Pivote nulo en la fila 0.")
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i - 1] * c[i - 1]
        if denom == 0.0:
            raise np.linalg.LinAlgError(f"Pivote nulo en la fila {i}.")
        if i < n - 1:
            c[i] = upper[i] / denom
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denom

    u = np.empty(n)
    u[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        u[i] = d[i] - c[i] * u[i + 1]
    return u


def solve_scipy(system: TridiagonalSystem) -> np.ndarray:
    """Solver de referencia: ``scipy.linalg.solve_banded``."""
    return solve_banded((1, 1), system.to_banded(), system.rhs)


SOLVERS = {"thomas": solve_thomas, "scipy": solve_scipy}


def solve(system: TridiagonalSystem, method: str = "thomas") -> np.ndarray:
    try:
        return SOLVERS[method](system)
    except KeyError:
        raise ValueError(f"Solver desconocido '{method}'. Opciones: {sorted(SOLVERS)}.") from None
