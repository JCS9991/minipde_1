"""Tests de MiniPDE (Actividad 1): ensamblaje, condiciones de contorno y caso de referencia."""

import numpy as np
import pytest

from minipde.boundary_conditions import Dirichlet, Robin
from minipde.mesh import Mesh1D
from minipde.models.diffusion_stationary import (
    DiffusionProblem,
    manufactured_case,
    two_layer_case,
)
from minipde.operators import interface_conductivity


# ---------------------------------------------------------------------------
# 1) Ensamblaje
# ---------------------------------------------------------------------------

def test_assembly_matches_hand_computation_n3():
    """Caso A con N=3 (h=0.5), media aritmetica: matriz y segundo miembro a mano."""
    problem, _ = manufactured_case()
    mesh, system, k_if = problem.assemble(3, "arithmetic")

    np.testing.assert_allclose(k_if, [1.25, 1.75])
    expected_A = np.array([[1.0, 0.0, 0.0],
                           [-2.5, 6.0, -3.5],
                           [0.0, -3.5, 8.5]])
    np.testing.assert_allclose(system.to_dense(), expected_A, atol=1e-14)

    h = 0.5
    u_inf = problem.bc_right.u_inf
    expected_b = np.array([
        300.0,
        h * problem.q(np.array([0.5]))[0],
        0.5 * h * problem.q(np.array([1.0]))[0] + 5.0 * u_inf,
    ])
    np.testing.assert_allclose(system.rhs, expected_b, rtol=1e-13)


def test_interface_conductivity_means():
    k = np.array([1.0, 4.0, 4.0, 2.0])
    np.testing.assert_allclose(interface_conductivity(k, "arithmetic"), [2.5, 4.0, 3.0])
    np.testing.assert_allclose(interface_conductivity(k, "harmonic"), [1.6, 4.0, 8.0 / 3.0])
    # Con k constante ambas medias coinciden
    kc = np.full(5, 3.0)
    np.testing.assert_allclose(interface_conductivity(kc, "harmonic"), 3.0)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        Mesh1D(1.0, 2)                      # menos de 3 nodos
    with pytest.raises(ValueError):
        Mesh1D(-1.0, 11)                    # longitud no positiva
    with pytest.raises(ValueError):
        Robin(h_c=-1.0, u_inf=300.0)        # h_c negativo
    with pytest.raises(ValueError):
        interface_conductivity(np.array([1.0, 0.0, 2.0]))   # k no positiva
    with pytest.raises(ValueError):
        interface_conductivity(np.array([1.0, 2.0]), "geometrica")


# ---------------------------------------------------------------------------
# 2) Condiciones de contorno
# ---------------------------------------------------------------------------

def _constant_k(value):
    return lambda x: np.full_like(x, value, dtype=float)


def test_dirichlet_is_imposed_exactly():
    problem, _ = manufactured_case(u_left=273.15)
    sol = problem.solve(21)
    assert sol.u[0] == 273.15


def test_robin_exact_for_linear_solution():
    """k constante, q=0: u = 300 + 10 x es solucion exacta del esquema (cualquier N)."""
    # -k u'(L) = -20 = h_c (u(L) - u_inf) con h_c=5, u(L)=310  =>  u_inf = 314
    problem = DiffusionProblem(1.0, _constant_k(2.0), _constant_k(0.0), Dirichlet(300.0), Robin(5.0, 314.0))
    for n in (3, 5, 21):
        sol = problem.solve(n)
        np.testing.assert_allclose(sol.u, 300.0 + 10.0 * sol.mesh.x, atol=1e-10)


def test_robin_constant_solution():
    """Sin fuente y con u_left = u_inf = T, la solucion es u = T."""
    problem = DiffusionProblem(1.0, _constant_k(1.0), _constant_k(0.0), Dirichlet(310.0), Robin(7.0, 310.0))
    sol = problem.solve(11)
    np.testing.assert_allclose(sol.u, 310.0, atol=1e-12)


def test_robin_limits():
    """h_c -> infinito: u(L) = u_inf (Dirichlet). h_c = 0: extremo aislado (u' = 0)."""
    big = DiffusionProblem(1.0, _constant_k(1.0), _constant_k(0.0), Dirichlet(300.0), Robin(1e12, 310.0))
    assert abs(big.solve(11).u[-1] - 310.0) < 1e-6

    insulated = DiffusionProblem(1.0, _constant_k(1.0), _constant_k(0.0), Dirichlet(300.0), Robin(0.0, 310.0))
    np.testing.assert_allclose(insulated.solve(11).u, 300.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 3) Caso de referencia (solucion manufacturada)
# ---------------------------------------------------------------------------

def _errors(problem, u_exact, n, interface):
    sol = problem.solve(n, interface)
    err = sol.u - u_exact(sol.mesh.x)
    return np.max(np.abs(err)), np.sqrt(sol.mesh.h * np.sum(err**2)), sol


def test_manufactured_solution_error_and_order():
    problem, u_exact = manufactured_case()
    for interface in ("arithmetic", "harmonic"):
        e_inf = [_errors(problem, u_exact, n, interface)[0] for n in (21, 41, 81, 161)]
        assert e_inf[-1] < 1e-5
        orders = np.log(np.array(e_inf[:-1]) / np.array(e_inf[1:])) / np.log(2.0)
        assert np.all(orders > 1.9) and np.all(orders < 2.1), orders


def test_solvers_agree_and_residual_is_small():
    problem, _ = manufactured_case()
    thomas = problem.solve(161, solver="thomas")
    scipy_ = problem.solve(161, solver="scipy")
    np.testing.assert_allclose(thomas.u, scipy_.u, atol=1e-9)
    assert thomas.residual < 1e-8


def test_physical_case_is_well_behaved():
    """Caso B: la solucion es finita, empieza en u_left y converge al refinar."""
    problem = two_layer_case()
    coarse = problem.solve(81, "harmonic")
    fine = problem.solve(161, "harmonic")
    assert np.all(np.isfinite(fine.u)) and fine.u[0] == 350.0
    # Misma temperatura en el extremo derecho (nodo comun) con diferencia pequena
    assert abs(coarse.u[-1] - fine.u[-1]) < 1e-2
