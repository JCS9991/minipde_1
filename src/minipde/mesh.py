"""Malla uniforme unidimensional.

Convencion: N nodos x_i = i*h, i = 0, ..., N-1, con h = L/(N-1).
El nodo 0 es la frontera izquierda (x=0) y el nodo N-1 la derecha (x=L).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Mesh1D:
    """Malla uniforme de ``n`` nodos sobre ``[0, length]``."""

    length: float
    n: int
    x: np.ndarray = field(init=False, repr=False)
    h: float = field(init=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError(f"La longitud debe ser positiva y finita (L={self.length}).")
        if int(self.n) != self.n or self.n < 3:
            raise ValueError(f"Se necesitan al menos 3 nodos enteros (N={self.n}).")
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "x", np.linspace(0.0, self.length, self.n))
        object.__setattr__(self, "h", self.length / (self.n - 1))

    @property
    def x_mid(self) -> np.ndarray:
        """Puntos medios x_{i+1/2}, i = 0, ..., N-2 (longitud N-1)."""
        return 0.5 * (self.x[:-1] + self.x[1:])

    @property
    def trapezoid_weights(self) -> np.ndarray:
        """Pesos de la regla del trapecio: h en nodos interiores y h/2 en los extremos."""
        w = np.full(self.n, self.h)
        w[0] = w[-1] = 0.5 * self.h
        return w

    def refined(self) -> "Mesh1D":
        """Malla con h/2 (duplica los intervalos: N -> 2N-1)."""
        return Mesh1D(self.length, 2 * self.n - 1)
