"""Checks of the strategies that the regression tests do not cover."""

import math

import pytest

from minres_ngsolve import (
    Continuation,
    ContinuationSettings,
    NestedIteration,
    combined_strategy,
    problems,
    solve,
)


def rates(errors):
    """Convergence rates with respect to h, which is halved by every uniform refinement."""
    return [math.log2(e0 / e1) for e0, e1 in zip(errors, errors[1:])]


def test_linear_problem_needs_no_newton_iteration():
    results = solve(problems.liu_yan_smooth(2.0), max_meshes=4)
    assert results.method == ["linear"] * 4
    assert results.newton_iterations == [0] * 4
    assert all(0.9 < rate < 1.1 for rate in rates(results.error))


def test_continuation_path_ends_exactly_at_the_target():
    results = solve(problems.liu_yan_smooth(1.55), Continuation(), max_meshes=1)
    values = [value for value, _, _ in results.path[0]]
    assert values == [2.0, 1.9, 1.8, 1.7, 1.6, 1.55]


def test_fixed_and_adaptive_steps_agree_when_newton_never_fails():
    fixed = solve(problems.liu_yan_smooth(1.5), Continuation(ContinuationSettings(adaptive_step=False)), max_meshes=3)
    adaptive = solve(problems.liu_yan_smooth(1.5), Continuation(), max_meshes=3)
    assert fixed.newton_iterations == adaptive.newton_iterations
    assert fixed.error == pytest.approx(adaptive.error, rel=1e-12)


def test_nested_iteration_without_fallback_matches_the_combined_strategy():
    nested = solve(problems.liu_yan_smooth(1.5), NestedIteration(), max_meshes=3)
    combined = solve(problems.liu_yan_smooth(1.5), combined_strategy(), max_meshes=3)
    assert nested.newton_iterations == combined.newton_iterations == [20, 8, 8]
    assert nested.method == ["continuation", "direct", "direct"]


def test_nested_iteration_without_fallback_reports_a_failure():
    results = solve(problems.liu_yan_smooth(1.5), NestedIteration(max_iterations_direct=3), max_meshes=3)
    assert results.converged == [True, False]
    assert results.newton_iterations[1] == 3


def test_fallback_restarts_the_continuation():
    results = solve(problems.liu_yan_smooth(1.5), combined_strategy(max_iterations_direct=3), max_meshes=2)
    assert results.method == ["continuation", "fallback"]
    # 3 iterations of the failed direct attempt plus the continuation of the original code
    assert results.newton_iterations == [20, 25]
