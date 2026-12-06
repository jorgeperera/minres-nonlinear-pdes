"""With the default choices of NGSolve, the module must give the results of NGSolve.

The tutorial uses the default settings of each library, so its results differ slightly from
those of the NGSolve version (the notebooks explain why). The direct solver and the transfer
of the solution to the refined mesh already follow NGSolve in the module, and the remaining
differences come from two choices, the quadrature of the load and the boundary values,
described in ``conftest.py``. With these choices replaced by those of NGSolve, the module must reproduce the reference results of ``benchmarks/p_laplacian/formulation1_reference.json``,
computed with NGSolve. This checks that the rest of the implementation follows the same
theory and the same algorithms. For every case and every mesh the test compares the number
of degrees of freedom and of Newton iterations (which must be equal), the norm of the
residual representative and the estimator (which must agree to a relative tolerance of
1e-8) and the error (relative tolerance 3e-3, see below). In the cases where the reference
run is expected to fail, only the number of iterations spent before giving up is compared.

The error is the integral of :math:`|\nabla(u - u_h)|^p` computed with a quadrature rule of
degree 10, after interpolating :math:`u` into polynomials of degree 8. NGSolve interpolates
by local projections and FEniCSx by point values, and the two libraries use different rules
of degree 10, so the errors differ by up to 2e-3. The residual representative is piecewise
linear, so the norm of its gradient is computed exactly by both libraries, and the
estimators agree to 3e-14 or better.

The uniform refinements of NGSolve and of FEniCSx produce the same meshes, which
``test_uniform_meshes`` checks through the number of degrees of freedom. The cases with
adaptive refinement are not compared, since the two libraries refine the marked elements in
different ways.
"""

import json
from pathlib import Path

import pytest

from minres_fenicsx import (
    Adaptive,
    Continuation,
    CrouzeixRaviartFormulation,
    DorflerMarking,
    HomotopySettings,
    NewtonSettings,
    Uniform,
    combined_strategy,
    problems,
    solve,
)

REFERENCE = Path(__file__).resolve().parents[3] / "benchmarks" / "p_laplacian" / "formulation1_reference.json"
CASES = json.loads(REFERENCE.read_text())["cases"]
RELATIVE_TOLERANCE = 1e-8
ERROR_TOLERANCE = 3e-3
#: The value of kappa used by the code that produced the reference values, for every p.
REFERENCE_KAPPA = 1e-12


def build_problem(problem_number, p, options):
    factory = {1: problems.liu_yan_smooth, 2: problems.liu_yan_singular}[problem_number]
    return factory(p, norm=options.get("norm", "euclidean"), regularization=REFERENCE_KAPPA)


def build_strategy(case, run):
    options = case["options"]
    newton = NewtonSettings(jacobian=options.get("jacobian", "symmetric"),
                            max_iterations=run.get("max_newton_iterations", 500))
    if case["strategy"] == "continuation":
        return Continuation(newton=newton)
    homotopy = HomotopySettings() if options.get("homotopy") else None
    return combined_strategy(newton=newton, max_iterations_direct=options["max_iterations_direct"], homotopy=homotopy)


def build_refinement(name):
    if name == "uniform":
        return Uniform()
    assert name == "adaptive_dorfler_0.5"
    # The reference code marked on the indicators eta_T.
    return Adaptive(DorflerMarking(theta=0.5), quantity="indicators")


PARAMETERS = [
    pytest.param(case_name, run, id=f"{case_name}-problem{run['problem']}-p{run['p']}")
    for case_name, case in CASES.items()
    if case["refinement"] == "uniform"
    for run in case["runs"]
]


@pytest.mark.parametrize("case_name, run", PARAMETERS)
def test_reproduces_reference(case_name, run, ngsolve_choices):
    case = CASES[case_name]
    problem = build_problem(run["problem"], run["p"], case["options"])
    results = solve(
        problem,
        strategy=build_strategy(case, run),
        refinement=build_refinement(case["refinement"]),
        max_meshes=len(run["ndofs"]),
    )
    expected_converged = run.get("converged", [True] * len(run["ndofs"]))
    assert results.converged == expected_converged
    assert results.ndofs == run["ndofs"]
    assert results.newton_iterations == run["newton_iterations"]
    for key in ("error", "residual_norm", "estimator"):
        computed = [value for value, ok in zip(getattr(results, key), expected_converged) if ok]
        expected = [value for value, ok in zip(run[key], expected_converged) if ok]
        tolerance = ERROR_TOLERANCE if key == "error" else RELATIVE_TOLERANCE
        assert computed == pytest.approx(expected, rel=tolerance), key


def test_uniform_meshes():
    ndofs = []
    for refinements in range(1, 6):
        mesh = problems.unit_square_mesh(refinements)
        ndofs.append(CrouzeixRaviartFormulation().space(mesh).dofmap.index_map.size_local)
    assert ndofs == [25, 81, 289, 1089, 4225]


def test_adaptive_refinement_first_meshes(ngsolve_choices):
    """With the choices of NGSolve, the first adaptive meshes have the numbers of degrees of
    freedom of the NGSolve version (tests/test_article.py of fem/ngsolve). The meshes separate
    later, because the two libraries refine the marked elements differently."""
    results = solve(problems.liu_yan_singular(1.5), strategy=combined_strategy(max_iterations_direct=30),
                    refinement=Adaptive(DorflerMarking(0.5)), max_meshes=5)
    assert results.ndofs == [25, 62, 113, 217, 433]
    assert results.newton_iterations[0] == 26
    assert results.newton_iterations[2] == 9 and results.newton_iterations[4] == 10
