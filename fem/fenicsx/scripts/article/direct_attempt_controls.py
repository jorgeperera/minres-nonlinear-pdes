"""Controls of the direct attempts of nested iteration on the pre-adapted mesh of Case 2.

Runs the pre-adapted case of ``case2_singular.py`` (Problem 2, :math:`p = 1.5`, uniform
refinement from the pre-adapted mesh) with variants of the strategy of the article and prints
the Newton iterations on each mesh. Every variant starts from the same pre-adapted mesh,
computed with the default choices of the module:

* the strategy of the scripts that reproduce the article (``common.STRATEGY``);
* the limit of 30 iterations of the article for the direct attempts;
* the quadrature of the load and the boundary values of NGSolve (``tests/conftest.py``);
* the initial guess with :math:`r_h = 0` on each refined mesh (only :math:`u_h` is copied
  from the previous mesh), which is not the algorithm of the article.

The README of this folder discusses the results, and their output is stored in
``data/article/direct_attempt_controls.txt``. Usage (from ``fem/fenicsx``)::

    python scripts/article/direct_attempt_controls.py > data/article/direct_attempt_controls.txt
"""

import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import STRATEGY  # noqa: E402

import minres_fenicsx.solver as solver_module  # noqa: E402
from minres_fenicsx import SolutionTransfer, combined_strategy, preadapt_mesh, problems, solve  # noqa: E402

P = 1.5
MAX_NDOFS = 200_000


class TransferWithoutResidual(SolutionTransfer):
    """Copies only :math:`u_h` to the refined mesh; the initial guess has :math:`r_h = 0`."""

    def save(self, state):
        super().save(state)
        self.copies[0].x.array[:] = 0.0


@contextmanager
def residual_set_to_zero():
    """Inside a ``with`` block, nested iteration starts each refined mesh from :math:`r_h = 0`."""
    saved = solver_module.SolutionTransfer
    solver_module.SolutionTransfer = TransferWithoutResidual
    try:
        yield
    finally:
        solver_module.SolutionTransfer = saved


def preadapted_mesh():
    return preadapt_mesh(problems.liu_yan_singular(P), problems.unit_square_mesh(), P)


def run(strategy, mesh=None):
    if mesh is None:
        mesh = preadapted_mesh()
    return solve(problems.liu_yan_singular(P, mesh=lambda: mesh), strategy=strategy, max_meshes=20,
                 max_ndofs=MAX_NDOFS)


def report(label, results):
    print(f"{label:<45} N = {results.ndofs}")
    print(f"{'':<45} Newton iterations {results.newton_iterations}, method {results.method}")
    print(f"{'':<45} error on the last mesh {results.error[-1]:.10e}")


if __name__ == "__main__":
    report("strategy of the scripts", run(STRATEGY))
    report("limit of 30 for the direct attempts", run(combined_strategy(max_iterations_direct=30)))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    import conftest  # noqa: E402  (the quadrature and the boundary values of NGSolve)

    import minres_fenicsx.problems.p_laplacian as p_laplacian_module  # noqa: E402
    import minres_fenicsx.system as system_module  # noqa: E402

    # The pre-adapted mesh is computed with the default choices, so that only the solves change.
    mesh = preadapted_mesh()
    saved = p_laplacian_module.PLaplacian.load, system_module.MinResSystem.lifting
    p_laplacian_module.PLaplacian.load = conftest.ngsolve_load
    system_module.MinResSystem.lifting = conftest.ngsolve_lifting
    try:
        report("quadrature and boundary values of NGSolve", run(STRATEGY, mesh))
    finally:
        p_laplacian_module.PLaplacian.load, system_module.MinResSystem.lifting = saved
    with residual_set_to_zero():
        report("initial guess with r_h = 0", run(STRATEGY))
