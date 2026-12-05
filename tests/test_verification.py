"""Tests de las herramientas de verificacion: normas, orden observado, convergencia y balance."""

import numpy as np
import pytest

from minipde.linear_solvers import residual_norm, solve
from minipde.mesh import Mesh1D
from minipde.models.diffusion_stationary import (
    Solution,
    global_balance,
    manufactured_case,
    manufactured_flux,
    manufactured_two_layer_case,
    two_layer_case,
)
from minipde.verification import (
    CONVERGENCE_COLUMNS,
    convergence_study,
    error_norms,
    observed_orders,
    self_convergence,
    solver_comparison,
    to_markdown,
)

N_VALUES = (21, 41, 81, 161)


def test_error_norms_known_values():
    mesh = Mesh1D(2.0, 11)
    linf, l2 = error_norms(np.full(11, 3.0), mesh)
    assert linf == 3.0
    # Con trapecio, sum(w) = L exactamente: ||3||_2 = 3 sqrt(L)
    np.testing.assert_allclose(l2, 3.0 * np.sqrt(2.0), rtol=1e-14)


def test_observed_orders_on_synthetic_errors():
    hs = [0.1, 0.05, 0.025, 0.0125]
    p2 = observed_orders([c * h**2 for c, h in zip([3.0] * 4, hs)], hs)
    np.testing.assert_allclose(p2, 2.0, atol=1e-12)
    p1 = observed_orders([0.5 * h for h in hs], hs)
    np.testing.assert_allclose(p1, 1.0, atol=1e-12)
    # Error nulo: orden no definido (NaN), no una excepcion
    assert np.isnan(observed_orders([1.0, 0.0], [0.1, 0.05])[0])
    with pytest.raises(ValueError):
        observed_orders([1.0, 0.5], [0.05, 0.1])   # h creciente
    with pytest.raises(ValueError):
        observed_orders([1.0], [0.1])              # una sola malla


def test_convergence_study_reaches_second_order():
    problem, u_exact = manufactured_case()
    for interface in ("arithmetic", "harmonic"):
        rows = convergence_study(problem, u_exact, N_VALUES, interface, flux_exact=manufactured_flux)
        assert [r.n for r in rows] == list(N_VALUES)
        assert np.isnan(rows[0].order_inf)
        for r in rows[1:]:
            assert 1.9 < r.order_inf < 2.1 and 1.9 < r.order_l2 < 2.1
        # Los flujos de frontera tambien convergen con orden 2
        for a, b in zip(rows[:-1], rows[1:]):
            assert 3.5 < a.flux_err_right / b.flux_err_right < 4.5
            assert 3.5 < a.flux_err_left / b.flux_err_left < 4.5
        assert all(r.residual < 1e-8 for r in rows)


def test_self_convergence_on_physical_case():
    """Caso B (sin solucion exacta): el orden por autoconvergencia tambien es ~2."""
    rows = self_convergence(two_layer_case(), N_VALUES, "harmonic")
    assert len(rows) == 3 and np.isnan(rows[0].order)
    assert all(1.9 < r.order < 2.1 for r in rows[1:])
    with pytest.raises(ValueError):
        self_convergence(two_layer_case(), (21, 40, 81))   # mallas no anidadas


def test_global_balance_closes_to_round_off():
    cases = [manufactured_case()[0], two_layer_case()]
    for problem in cases:
        for interface in ("arithmetic", "harmonic"):
            sol = problem.solve(81, interface)
            bal = global_balance(problem, sol)
            assert bal.relative_defect < 1e-10, (interface, bal)


def test_global_balance_matches_exact_flux_in_manufactured_case():
    problem, _ = manufactured_case()
    bal = global_balance(problem, problem.solve(161))
    j_ex = manufactured_flux(np.array([0.0, 1.0]))
    np.testing.assert_allclose([bal.flux_left, bal.flux_right], j_ex, atol=2e-5)


def test_global_balance_detects_missing_robin_source():
    """Si la fila Robin olvida la fuente de la media celda, el balance lo delata."""
    problem, _ = manufactured_case()
    mesh, system, k_if = problem.assemble(21)
    q_last = problem.q(mesh.x)[-1]
    system.rhs[-1] -= 0.5 * mesh.h * q_last            # error deliberado
    u = solve(system)
    wrong = Solution(mesh, u, system, k_if, residual_norm(system, u))
    bal = global_balance(problem, wrong)
    np.testing.assert_allclose(bal.defect, -0.5 * mesh.h * q_last, rtol=1e-6)
    assert bal.relative_defect > 1e-3


def test_markdown_table_has_expected_shape():
    problem, u_exact = manufactured_case()
    rows = convergence_study(problem, u_exact, N_VALUES, flux_exact=manufactured_flux)
    lines = to_markdown(rows, CONVERGENCE_COLUMNS).strip().splitlines()
    assert len(lines) == 2 + len(N_VALUES)             # cabecera + separador + filas
    assert lines[2].count("—") == 2                    # sin orden en la primera malla


def test_manufactured_two_layer_case_second_order_with_steep_k():
    """Caso A2: k con transicion brusca y solucion exacta; ambas medias dan orden 2."""
    problem, u_exact = manufactured_two_layer_case()
    for interface in ("arithmetic", "harmonic"):
        rows = convergence_study(problem, u_exact, N_VALUES, interface)
        assert rows[-1].err_inf < 1e-3
        assert all(1.9 < r.order_inf < 2.1 for r in rows[1:]), (interface, rows)


def test_solver_comparison_thomas_scipy_dense_agree():
    problem, _ = manufactured_case()
    for row in solver_comparison(problem, (21, 81, 161)):
        assert row.diff_thomas_scipy < 1e-8 and row.diff_thomas_dense < 1e-8
        assert row.residual_thomas < 1e-8 and row.residual_scipy < 1e-8
