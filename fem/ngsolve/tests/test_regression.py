"""Regression tests: the solver must reproduce the results of the code used for the article.

The reference values are stored in ``benchmarks/p_laplacian/formulation1_reference.json``.
For every case and every mesh the test compares the number of degrees of freedom and of
Newton iterations (which must be equal) and the error, the norm of the residual
representative and the estimator (which must agree to a relative tolerance of 1e-8). In the
cases where the reference run is expected to fail, only the number of iterations spent
before giving up is compared.
"""

import json
from pathlib import Path

import pytest

from minres_ngsolve import (
    Adaptive,
    Continuation,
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
    for run in case["runs"]
]


@pytest.mark.parametrize("case_name, run", PARAMETERS)
def test_reproduces_reference(case_name, run):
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
        assert computed == pytest.approx(expected, rel=RELATIVE_TOLERANCE), key
