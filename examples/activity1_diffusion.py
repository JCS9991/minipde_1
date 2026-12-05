"""Actividad 1: caso completo reproducible.

    python examples/activity1_diffusion.py

Genera en ``figures/`` (sin pasos manuales):
  - actividad1_soluciones.png            solucion numerica vs exacta (A) y perfil (B)
  - actividad1_convergencia.png          error vs h en escala log-log con recta h^2
  - tabla_convergencia_A_<media>.md/csv  caso A (solucion manufacturada)
  - tabla_convergencia_A2_<media>.md/csv caso A2 (manufacturada con k de dos materiales)
  - tabla_solvers_A.md/csv               Thomas (propio) vs SciPy vs NumPy denso
  - tabla_autoconvergencia_B_<media>.md/csv  caso B (sin solucion exacta)

Todos los parametros del experimento estan en este fichero (no dentro del solver).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np

from minipde.models.diffusion_stationary import (
    global_balance,
    manufactured_case,
    manufactured_flux,
    manufactured_two_layer_case,
    two_layer_case,
)
from minipde.verification import (
    CONVERGENCE_COLUMNS,
    SELF_COLUMNS,
    SOLVER_COLUMNS,
    convergence_study,
    save_csv,
    self_convergence,
    solver_comparison,
    to_markdown,
)

# --- Parametros del caso en cuestión -------------------------------------------
N_VALUES = (21, 41, 81, 161)             # N -> 2N-1: h se divide por 2 en cada paso
INTERFACES = ("arithmetic", "harmonic")  # medias de k en las interfaces
N_PLOT_CASE_A = 21                       # malla de la figura de la solucion (caso A)
N_PROFILE_CASE_B = 161                   # malla del perfil del caso B
INTERFACE_CASE_B = "harmonic"
FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"


def save_table(name: str, rows, columns) -> None:
    (FIGURES_DIR / f"{name}.md").write_text(to_markdown(rows, columns), encoding="utf-8")
    save_csv(rows, columns, FIGURES_DIR / f"{name}.csv")


def plot_convergence(studies: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    styles = {"arithmetic": "o", "harmonic": "s"}
    for interface, rows in studies.items():
        h = [r.h for r in rows]
        ax.loglog(h, [r.err_inf for r in rows], styles[interface] + "-", label=f"L∞, media {interface}")
        ax.loglog(h, [r.err_l2 for r in rows], styles[interface] + "--", mfc="none",
                  label=f"L2, media {interface}")
    first = studies[INTERFACES[0]][0]
    h_ref = np.array([studies[INTERFACES[0]][-1].h, first.h])
    ax.loglog(h_ref, 0.5 * first.err_inf * (h_ref / first.h) ** 2, "k:", label="referencia $h^2$")
    ax.set_xlabel("h [m]")
    ax.set_ylabel("error en u [K]")
    ax.set_title("Caso A: convergencia")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actividad1_convergencia.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)

    # ---------------- Caso A: verificacion con solucion manufacturada -------
    problem_a, u_exact = manufactured_case()
    studies = {}
    for interface in INTERFACES:
        rows = convergence_study(problem_a, u_exact, N_VALUES, interface,
                                 flux_exact=manufactured_flux)
        studies[interface] = rows
        save_table(f"tabla_convergencia_A_{interface}", rows, CONVERGENCE_COLUMNS)
        print(f"\nCaso A, media {interface}:\n{to_markdown(rows, CONVERGENCE_COLUMNS)}")
    plot_convergence(studies)

    rows = solver_comparison(problem_a, N_VALUES, "arithmetic")
    save_table("tabla_solvers_A", rows, SOLVER_COLUMNS)
    print(f"\nCaso A, comparacion de solvers lineales:\n{to_markdown(rows, SOLVER_COLUMNS)}")

    sol_a = problem_a.solve(N_PLOT_CASE_A, interface="arithmetic")

    # ---------------- Caso A2: manufacturada con k de dos materiales --------
    problem_a2, u_exact_a2 = manufactured_two_layer_case()
    for interface in INTERFACES:
        rows = convergence_study(problem_a2, u_exact_a2, N_VALUES, interface)
        save_table(f"tabla_convergencia_A2_{interface}", rows, CONVERGENCE_COLUMNS)
        print(f"\nCaso A2, media {interface}:\n{to_markdown(rows, CONVERGENCE_COLUMNS)}")

    # ---------------- Caso B: caso fisico con k(x) variable -----------------
    problem_b = two_layer_case()
    for interface in INTERFACES:
        rows = self_convergence(problem_b, N_VALUES, interface)
        save_table(f"tabla_autoconvergencia_B_{interface}", rows, SELF_COLUMNS)
        print(f"\nCaso B, media {interface} (autoconvergencia):\n{to_markdown(rows, SELF_COLUMNS)}")

    sol_b = problem_b.solve(N_PROFILE_CASE_B, interface=INTERFACE_CASE_B)
    bal_b = global_balance(problem_b, sol_b)
    print(f"Caso B (N={N_PROFILE_CASE_B}, media {INTERFACE_CASE_B}): "
          f"u(0) = {sol_b.u[0]:.2f} K, u(L) = {sol_b.u[-1]:.2f} K")
    print(f"  J(0) = {bal_b.flux_left:.3f} W/m2, J(L) = {bal_b.flux_right:.3f} W/m2, "
          f"integral q = {bal_b.source:.3f} W/m2, defecto = {bal_b.defect:.2e}")

    # ---------------- Figura de soluciones ----------------------------------
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 4))

    xf = np.linspace(0.0, problem_a.length, 400)
    ax_a.plot(xf, u_exact(xf), "k-", label="Exacta")
    ax_a.plot(sol_a.mesh.x, sol_a.u, "o", ms=4, label=f"Numérica (N={N_PLOT_CASE_A})")
    ax_a.set_xlabel("x [m]")
    ax_a.set_ylabel("u [K]")
    ax_a.set_title("Caso A: solución manufacturada")
    ax_a.legend()

    ax_b.plot(sol_b.mesh.x, sol_b.u, "C1-", label="u(x)")
    ax_b.set_xlabel("x [m]")
    ax_b.set_ylabel("u [K]")
    ax_b.set_title("Caso B: dos materiales")
    ax_k = ax_b.twinx()
    ax_k.plot(sol_b.mesh.x, problem_b.k(sol_b.mesh.x), "C0--", label="k(x)")
    ax_k.set_ylabel("k [W/(m K)]")
    lines = ax_b.get_lines() + ax_k.get_lines()
    ax_b.legend(lines, [ln.get_label() for ln in lines], loc="center left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actividad1_soluciones.png", dpi=150)
    plt.close(fig)
    print(f"\nFiguras y tablas guardadas en {FIGURES_DIR}")


if __name__ == "__main__":
    main()
