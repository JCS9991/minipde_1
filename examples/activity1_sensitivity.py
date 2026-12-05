"""Experimento de diagnostico (opcional): ¿detecta el estudio de convergencia un esquema mal hecho?

    python examples/activity1_sensitivity.py

Se rompe a proposito, una a una, cuatro piezas del esquema del caso A y se mide el
orden observado. Un estudio de verificacion útil debe detectar estos errores: el
esquema correcto da orden 2 y las variantes erroneas caen a orden 1.
Genera figures/tabla_sensibilidad_A.md/csv.
"""

from pathlib import Path

import numpy as np

from minipde.boundary_conditions import apply_left_dirichlet, apply_right_robin
from minipde.linear_solvers import solve
from minipde.mesh import Mesh1D
from minipde.models.diffusion_stationary import manufactured_case
from minipde.operators import assemble_interior, interface_conductivity
from minipde.verification import error_norms, observed_orders

N_VALUES = (21, 41, 81, 161)
FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"


def assemble_variant(problem, mesh, interface, robin):
    """Ensambla el caso con la pieza indicada sustituida por una version erronea."""
    k, q, bc = problem.k(mesh.x), problem.q(mesh.x), problem.bc_right
    h = mesh.h
    k_if = interface(k) if callable(interface) else interface_conductivity(k, interface)
    system = assemble_interior(mesh, k_if, q)
    apply_left_dirichlet(system, problem.bc_left)
    if robin == "half_cell":                      # correcto
        apply_right_robin(system, bc, k_if[-1], h, q[-1])
    elif robin == "naive":                        # k del nodo y sin fuente de media celda
        system.lower[-1] = -k[-1] / h
        system.diag[-1] = k[-1] / h + bc.h_c
        system.rhs[-1] = bc.h_c * bc.u_inf
    elif robin == "no_source":                    # olvida (h/2) q_{N-1}
        apply_right_robin(system, bc, k_if[-1], h, q[-1])
        system.rhs[-1] -= 0.5 * h * q[-1]
    return system


VARIANTS = {
    "Esquema correcto": ("arithmetic", "half_cell"),
    "Robin ingenuo (k del nodo, sin media celda)": ("arithmetic", "naive"),
    "Robin sin fuente de media celda": ("arithmetic", "no_source"),
    "k en interfaz = k_i (valor izquierdo)": (lambda k: k[:-1].copy(), "half_cell"),
    "k en interfaz = max(k_i, k_{i+1})": (lambda k: np.maximum(k[:-1], k[1:]), "half_cell"),
}


def main() -> None:
    problem, u_exact = manufactured_case()
    lines = ["| Variante | Error L∞ (N=161) | p (21→41) | p (41→81) | p (81→161) |",
             "|---|---:|---:|---:|---:|"]
    csv_lines = ["variante,err_inf_N161,p_21_41,p_41_81,p_81_161"]
    for name, (interface, robin) in VARIANTS.items():
        errs, hs = [], []
        for n in N_VALUES:
            mesh = Mesh1D(problem.length, n)
            u = solve(assemble_variant(problem, mesh, interface, robin))
            errs.append(error_norms(u - u_exact(mesh.x), mesh)[0])
            hs.append(mesh.h)
        p = observed_orders(errs, hs)
        lines.append(f"| {name} | {errs[-1]:.3e} | " + " | ".join(f"{v:.3f}" for v in p) + " |")
        csv_lines.append(f'"{name}",{errs[-1]!r},' + ",".join(repr(float(v)) for v in p))
    table = "\n".join(lines) + "\n"
    print(table)
    FIGURES_DIR.mkdir(exist_ok=True)
    (FIGURES_DIR / "tabla_sensibilidad_A.md").write_text(table, encoding="utf-8")
    (FIGURES_DIR / "tabla_sensibilidad_A.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
