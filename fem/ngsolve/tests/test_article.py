"""Checks against the numbers reported in the article for the pre-adapted mesh, the problem
in three dimensions and adaptive refinement (combined strategy, direct attempts of at most
30 Newton iterations)."""

from minres_ngsolve import (
    Adaptive,
    CrouzeixRaviartFormulation,
    DorflerMarking,
    MinResSystem,
    combined_strategy,
    preadapt_mesh,
    problems,
    solve,
)

STRATEGY = combined_strategy(max_iterations_direct=30)


def test_preadapted_mesh():
    p = 1.5
    mesh = preadapt_mesh(problems.liu_yan_singular(p), problems.unit_square_mesh(), p)
    assert MinResSystem(problems.liu_yan_singular(p), CrouzeixRaviartFormulation(), mesh).ndofs == 744
    results = solve(problems.liu_yan_singular(p, mesh=lambda: mesh), strategy=STRATEGY, max_meshes=2)
    assert results.ndofs == [744, 2883]
    assert results.newton_iterations == [28, 15]


def test_three_dimensions():
    results = solve(problems.liu_yan_smooth(3.0, dimension=3), strategy=STRATEGY, max_meshes=2)
    assert results.ndofs == [251, 1821]
    assert results.newton_iterations == [47, 8]


def test_adaptive_refinement_on_contributions():
    results = solve(problems.liu_yan_singular(1.5), strategy=STRATEGY,
                    refinement=Adaptive(DorflerMarking(0.5)), max_meshes=5)
    assert results.ndofs == [25, 62, 113, 217, 433]
    assert results.newton_iterations[0] == 26
    assert results.newton_iterations[2] == 9 and results.newton_iterations[4] == 10
