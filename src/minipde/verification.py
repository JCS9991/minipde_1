"""Herramientas de verificacion: normas de error, orden observado y estudios de refinamiento.

- ``convergence_study``: con solucion exacta (caso A). Errores L-infinito y L2
  discreto, orden observado, residuo algebraico, defecto de balance y errores de flujo.
- ``self_convergence``: sin solucion exacta (caso B). Compara cada malla con la
  siguiente (mas fina) en los nodos comunes.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .mesh import Mesh1D
from .models.diffusion_stationary import DiffusionProblem, global_balance

NAN = float("nan")


# ---------------------------------------------------------------------------
# Normas y orden observado
# ---------------------------------------------------------------------------

def error_norms(error: np.ndarray, mesh: Mesh1D) -> tuple[float, float]:
    """Normas L-infinito y L2 discreta (regla del trapecio) de un error nodal."""
    e = np.asarray(error, dtype=float)
    if e.shape != mesh.x.shape:
        raise ValueError("El error debe tener un valor por nodo.")
    linf = float(np.max(np.abs(e)))
    l2 = float(np.sqrt(np.dot(mesh.trapezoid_weights, e**2)))
    return linf, l2


def observed_orders(errors: Sequence[float], hs: Sequence[float]) -> np.ndarray:
    """p_j = log(E_j / E_{j+1}) / log(h_j / h_{j+1}) entre mallas consecutivas.

    Con h_{j+1} = h_j / 2 es la formula p = log(E_h / E_{h/2}) / log 2 del enunciado.
    Devuelve NaN donde el error es nulo (el logaritmo no esta definido).
    """
    e = np.asarray(errors, dtype=float)
    h = np.asarray(hs, dtype=float)
    if e.size != h.size or e.size < 2:
        raise ValueError("Se necesitan al menos dos mallas con un error y un h cada una.")
    if np.any(np.diff(h) >= 0):
        raise ValueError("Los pasos h deben ir decreciendo (mallas cada vez mas finas).")
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
    return np.where((e[:-1] > 0) & (e[1:] > 0), p, np.nan)


def _check_n_values(n_values: Sequence[int], require_halving: bool = False) -> list[int]:
    n_list = [int(n) for n in n_values]
    if len(n_list) < 2 or any(b <= a for a, b in zip(n_list, n_list[1:])):
        raise ValueError("n_values debe tener al menos dos valores estrictamente crecientes.")
    if require_halving and any(b - 1 != 2 * (a - 1) for a, b in zip(n_list, n_list[1:])):
        raise ValueError("Cada malla debe duplicar los intervalos de la anterior (N -> 2N-1).")
    return n_list


# ---------------------------------------------------------------------------
# Estudio con solucion exacta
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConvergenceRow:
    n: int
    h: float
    err_inf: float
    err_l2: float
    order_inf: float          # NaN en la primera malla
    order_l2: float
    residual: float           # ||A u - b||_inf
    balance_defect: float     # |J(L) - J(0) - integral q|
    flux_err_left: float      # |J_num(0) - J_exacto(0)|  (NaN si no hay flujo exacto)
    flux_err_right: float


def convergence_study(
    problem: DiffusionProblem,
    u_exact: Callable[[np.ndarray], np.ndarray],
    n_values: Sequence[int],
    interface: str = "arithmetic",
    solver: str = "thomas",
    flux_exact: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> list[ConvergenceRow]:
    """Resuelve en cada malla y mide errores, orden observado, residuo y balance."""
    n_list = _check_n_values(n_values)

    partial = []
    for n in n_list:
        sol = problem.solve(n, interface=interface, solver=solver)
        err = sol.u - np.asarray(u_exact(sol.mesh.x), dtype=float)
        e_inf, e_l2 = error_norms(err, sol.mesh)
        bal = global_balance(problem, sol)
        if flux_exact is None:
            f_left = f_right = NAN
        else:
            j_ex = np.asarray(flux_exact(np.array([0.0, problem.length])), dtype=float)
            f_left, f_right = abs(bal.flux_left - j_ex[0]), abs(bal.flux_right - j_ex[1])
        partial.append((n, sol.mesh.h, e_inf, e_l2, sol.residual, abs(bal.defect), f_left, f_right))

    hs = [p[1] for p in partial]
    p_inf = np.concatenate([[NAN], observed_orders([p[2] for p in partial], hs)])
    p_l2 = np.concatenate([[NAN], observed_orders([p[3] for p in partial], hs)])
    return [
        ConvergenceRow(n, h, ei, e2, float(pi), float(p2), res, dfc, fl, fr)
        for (n, h, ei, e2, res, dfc, fl, fr), pi, p2 in zip(partial, p_inf, p_l2)
    ]


# ---------------------------------------------------------------------------
# Estudio sin solucion exacta (autoconvergencia)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SelfConvergenceRow:
    n_coarse: int
    n_fine: int
    diff_inf: float           # max |u_h - u_{h/2}| en los nodos de la malla gruesa
    order: float              # NaN en la primera pareja
    balance_defect: float     # defecto de balance de la malla fina


def self_convergence(
    problem: DiffusionProblem,
    n_values: Sequence[int],
    interface: str = "harmonic",
    solver: str = "thomas",
) -> list[SelfConvergenceRow]:
    """Diferencias entre mallas consecutivas y orden observado (sin solucion exacta).

    Si u_h - u = C h^p, entonces ||u_h - u_{h/2}|| ~ C (1 - 2^-p) h^p, de modo que el
    cociente de dos diferencias consecutivas da 2^p. Requiere mallas anidadas
    (N -> 2N-1) para comparar en los nodos comunes.
    """
    n_list = _check_n_values(n_values, require_halving=True)
    sols = [problem.solve(n, interface=interface, solver=solver) for n in n_list]
    diffs = [
        float(np.max(np.abs(coarse.u - fine.u[::2]))) for coarse, fine in zip(sols[:-1], sols[1:])
    ]
    orders = [NAN] + [float(np.log(d0 / d1) / np.log(2.0)) for d0, d1 in zip(diffs[:-1], diffs[1:])]
    return [
        SelfConvergenceRow(n_list[j], n_list[j + 1], diffs[j], orders[j],
                           abs(global_balance(problem, sols[j + 1]).defect))
        for j in range(len(diffs))
    ]


# ---------------------------------------------------------------------------
# Tablas (Markdown y CSV)
# ---------------------------------------------------------------------------

CONVERGENCE_COLUMNS = [
    ("n", "N", "d"), ("h", "h", ".4g"),
    ("err_inf", "Error L∞", ".3e"), ("err_l2", "Error L2", ".3e"),
    ("order_inf", "p (L∞)", ".3f"), ("order_l2", "p (L2)", ".3f"),
    ("residual", "Residuo", ".2e"), ("balance_defect", "Balance", ".2e"),
    ("flux_err_left", "Err. flujo x=0", ".3e"), ("flux_err_right", "Err. flujo x=L", ".3e"),
]

SELF_COLUMNS = [
    ("n_coarse", "N (gruesa)", "d"), ("n_fine", "N (fina)", "d"),
    ("diff_inf", "‖u_h − u_h/2‖∞", ".3e"), ("order", "p observado", ".3f"),
    ("balance_defect", "Balance", ".2e"),
]


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and not np.isfinite(value))


def to_markdown(rows: Sequence, columns) -> str:
    """Tabla Markdown; las columnas totalmente vacias (NaN) se omiten."""
    records = [asdict(r) for r in rows]
    cols = [c for c in columns if not all(_is_missing(rec[c[0]]) for rec in records)]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |",
             "|" + "|".join("---:" for _ in cols) + "|"]
    for rec in records:
        cells = ["—" if _is_missing(rec[k]) else format(rec[k], spec) for k, _, spec in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save_csv(rows: Sequence, columns, path: Path) -> None:
    """CSV con los valores sin redondear (NaN como celda vacia)."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([c[1] for c in columns])
        for r in rows:
            rec = asdict(r)
            writer.writerow(["" if _is_missing(rec[k]) else repr(rec[k]) for k, _, _ in columns])


# ---------------------------------------------------------------------------
# Comparacion de solvers lineales
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SolverComparisonRow:
    n: int
    diff_thomas_scipy: float     # max |u_Thomas - u_SciPy|
    diff_thomas_dense: float     # max |u_Thomas - u_np.linalg.solve|
    residual_thomas: float       # ||A u - b||_inf
    residual_scipy: float


def solver_comparison(
    problem: DiffusionProblem, n_values: Sequence[int], interface: str = "arithmetic"
) -> list[SolverComparisonRow]:
    """Compara el solver propio (Thomas) con SciPy (banded) y con NumPy denso."""
    rows = []
    for n in _check_n_values(n_values):
        thomas = problem.solve(n, interface, solver="thomas")
        scipy_ = problem.solve(n, interface, solver="scipy")
        dense = np.linalg.solve(thomas.system.to_dense(), thomas.system.rhs)
        rows.append(SolverComparisonRow(
            n,
            float(np.max(np.abs(thomas.u - scipy_.u))),
            float(np.max(np.abs(thomas.u - dense))),
            thomas.residual,
            scipy_.residual,
        ))
    return rows


SOLVER_COLUMNS = [
    ("n", "N", "d"),
    ("diff_thomas_scipy", "‖Thomas − SciPy‖∞", ".2e"),
    ("diff_thomas_dense", "‖Thomas − denso‖∞", ".2e"),
    ("residual_thomas", "Residuo Thomas", ".2e"),
    ("residual_scipy", "Residuo SciPy", ".2e"),
]
