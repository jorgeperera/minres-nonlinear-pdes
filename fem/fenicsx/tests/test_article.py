"""Regression checks of the pre-adapted mesh and of adaptive refinement with the default
choices of FEniCSx (combined strategy, direct attempts of at most 50 Newton iterations), as
in notebook 08. The numbers differ from those of the NGSolve version; Section 9 of
notebook 08 explains why."""

from minres_fenicsx import (
    Adaptive,
    CrouzeixRaviartFormulation,
    DorflerMarking,
    MinResSystem,
    combined_strategy,
    preadapt_mesh,
    problems,
    solve,
)

STRATEGY = combined_strategy(max_iterations_direct=50)


def test_preadapted_mesh():
    p = 1.5
    mesh = preadapt_mesh(problems.liu_yan_singular(p), problems.unit_square_mesh(), p)
    assert MinResSystem(problems.liu_yan_singular(p), CrouzeixRaviartFormulation(), mesh).ndofs == 939
    results = solve(problems.liu_yan_singular(p, mesh=lambda: mesh), strategy=STRATEGY, max_meshes=2)
    assert results.ndofs == [939, 3653]
    assert results.newton_iterations == [25, 12]


def test_adaptive_refinement_on_contributions():
    results = solve(problems.liu_yan_singular(1.5), strategy=STRATEGY,
                    refinement=Adaptive(DorflerMarking(0.5)), max_meshes=5)
    assert results.ndofs == [25, 62, 111, 213, 358]
    assert results.newton_iterations == [27, 11, 8, 9, 9]
