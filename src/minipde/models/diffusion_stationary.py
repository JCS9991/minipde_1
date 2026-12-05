"""Modelo: difusion estacionaria 1D con conductividad variable.

    -(k(x) u')' = q(x),   0 < x < L
    u(0) = u_left,        -k(L) u'(L) = h_c (u(L) - u_inf)

Unidades (SI): x, L [m]; u [K]; k [W/(m K)]; q [W/m^3]; h_c [W/(m^2 K)].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..boundary_conditions import Dirichlet, Robin, apply_left_dirichlet, apply_right_robin
from ..linear_solvers import TridiagonalSystem, residual_norm, solve
from ..mesh import Mesh1D
from ..operators import assemble_interior, interface_conductivity

ScalarField = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Solution:
    """Resultado de resolver el problema en una malla."""

    mesh: Mesh1D
    u: np.ndarray
    system: TridiagonalSystem
    k_interface: np.ndarray
    residual: float


@dataclass(frozen=True)
class DiffusionProblem:
    """Definicion del problema: no contiene malla ni solver."""

    length: float
    k: ScalarField
    q: ScalarField
    bc_left: Dirichlet
    bc_right: Robin

    def __post_init__(self) -> None:
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError(f"La longitud debe ser positiva y finita (L={self.length}).")

    def assemble(self, n: int, interface: str = "arithmetic") -> tuple[Mesh1D, TridiagonalSystem, np.ndarray]:
        """Construye el sistema A u = b en una malla de ``n`` nodos."""
        mesh = Mesh1D(self.length, n)
        k_nodes = np.asarray(self.k(mesh.x), dtype=float)
        q_nodes = np.asarray(self.q(mesh.x), dtype=float)
        if k_nodes.shape != mesh.x.shape or q_nodes.shape != mesh.x.shape:
            raise ValueError("k(x) y q(x) deben devolver un array con la forma de x.")

        k_if = interface_conductivity(k_nodes, interface)
        system = assemble_interior(mesh, k_if, q_nodes)
        apply_left_dirichlet(system, self.bc_left)
        apply_right_robin(system, self.bc_right, k_if[-1], mesh.h, q_nodes[-1])
        return mesh, system, k_if

    def solve(self, n: int, interface: str = "arithmetic", solver: str = "thomas") -> Solution:
        mesh, system, k_if = self.assemble(n, interface)
        u = solve(system, solver)
        return Solution(mesh, u, system, k_if, residual_norm(system, u))


# ---------------------------------------------------------------------------
# Casos concretos
# ---------------------------------------------------------------------------

def manufactured_case(u_left: float = 300.0, h_c: float = 5.0):
    """Caso A: L=1, k=1+x, u_ex = u_left + sin(pi x / 3).

    Devuelve ``(problema, u_exacta)``. q y u_inf se deducen de u_ex para que
    sea solucion exacta del problema continuo.
    """
    length = 1.0
    a = np.pi / 3.0

    def k(x):
        return 1.0 + x

    def u_exact(x):
        return u_left + np.sin(a * x)

    def q(x):
        # q = -(k u')' con u' = a cos(a x)
        return (1.0 + x) * a**2 * np.sin(a * x) - a * np.cos(a * x)

    k_end = k(length)
    du_end = a * np.cos(a * length)
    u_inf = u_exact(length) + k_end * du_end / h_c

    problem = DiffusionProblem(length, k, q, Dirichlet(u_left), Robin(h_c, u_inf))
    return problem, u_exact


def two_layer_case(
    length: float = 0.5,
    k1: float = 50.0,
    k2: float = 5.0,
    x_c: float = 0.25,
    width: float = 0.05,
    q0: float = 2.0e3,
    u_left: float = 350.0,
    h_c: float = 25.0,
    u_inf: float = 293.0,
) -> DiffusionProblem:
    """Caso B: dos materiales con transicion suave (tanh) y fuente constante."""
    if width <= 0:
        raise ValueError("El ancho de transicion debe ser positivo.")

    def k(x):
        return k1 + 0.5 * (k2 - k1) * (1.0 + np.tanh((x - x_c) / width))

    def q(x):
        return np.full_like(x, q0, dtype=float)

    return DiffusionProblem(length, k, q, Dirichlet(u_left), Robin(h_c, u_inf))


def manufactured_two_layer_case(
    length: float = 0.5,
    k1: float = 50.0,
    k2: float = 5.0,
    x_c: float = 0.25,
    width: float = 0.05,
    amplitude: float = 10.0,
    u_left: float = 350.0,
    h_c: float = 25.0,
):
    """Caso A2: solucion manufacturada con la k de dos materiales del caso B.

    u_ex = u_left + amplitude * sin(pi x / (3 L)); q = -(k u_ex')' se deduce
    analiticamente (incluye el termino k'(x)) y u_inf se obtiene de la condicion
    de Robin. Devuelve ``(problema, u_exacta)``.

    Ojo: aqui u_ex es suave y el flujo k u' varia bruscamente; en el caso fisico
    ocurre lo contrario (el flujo es suave y u' ~ 1/k varia bruscamente).
    """
    if width <= 0:
        raise ValueError("El ancho de transicion debe ser positivo.")
    a = np.pi / (3.0 * length)

    def k(x):
        return k1 + 0.5 * (k2 - k1) * (1.0 + np.tanh((x - x_c) / width))

    def dk(x):
        return 0.5 * (k2 - k1) / width / np.cosh((x - x_c) / width) ** 2

    def u_exact(x):
        return u_left + amplitude * np.sin(a * x)

    def q(x):
        # q = -(k u')' = -k' u' - k u''
        return -dk(x) * amplitude * a * np.cos(a * x) + k(x) * amplitude * a**2 * np.sin(a * x)

    u_inf = u_exact(length) + k(length) * amplitude * a * np.cos(a * length) / h_c
    problem = DiffusionProblem(length, k, q, Dirichlet(u_left), Robin(h_c, u_inf))
    return problem, u_exact


def manufactured_flux(x: np.ndarray) -> np.ndarray:
    """Flujo exacto J = -k u' del caso A (no depende de u_left ni de h_c)."""
    a = np.pi / 3.0
    return -(1.0 + x) * a * np.cos(a * x)


# ---------------------------------------------------------------------------
# Balance global de energia
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Balance:
    """Balance global J(L) - J(0) = integral de q  (J = -k u', positivo hacia +x).

    Todas las magnitudes en W/m^2 (potencia por unidad de area de la seccion).
    """

    flux_left: float    # J(0): flujo en la frontera Dirichlet (reaccion)
    flux_right: float   # J(L) = h_c (u(L) - u_inf): flujo que sale por Robin
    source: float       # integral de q con la regla del trapecio
    defect: float       # J(L) - J(0) - integral de q

    @property
    def relative_defect(self) -> float:
        scale = max(abs(self.flux_left), abs(self.flux_right), abs(self.source))
        return abs(self.defect) / scale if scale > 0 else abs(self.defect)


def global_balance(problem: DiffusionProblem, solution: Solution) -> Balance:
    """Balance global discreto de flujo y fuente.

    J(0) se obtiene con el balance en la media celda [0, h/2]:
        J(0) = F_{1/2} - (h/2) q_0,   F_{1/2} = -k_{1/2} (u_1 - u_0) / h.
    Con el esquema conservativo, sumar los balances de todas las celdas hace que
    los flujos interiores se cancelen, de modo que el defecto debe ser del orden
    del error de redondeo. Es un chequeo de conservacion (y de las fronteras),
    no una medida del error de discretizacion.
    """
    mesh, u = solution.mesh, solution.u
    h = mesh.h
    q = np.asarray(problem.q(mesh.x), dtype=float)

    flux_half = -solution.k_interface[0] * (u[1] - u[0]) / h
    flux_left = float(flux_half - 0.5 * h * q[0])
    flux_right = float(problem.bc_right.h_c * (u[-1] - problem.bc_right.u_inf))
    source = float(np.dot(mesh.trapezoid_weights, q))
    return Balance(flux_left, flux_right, source, flux_right - flux_left - source)
