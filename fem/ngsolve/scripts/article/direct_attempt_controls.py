"""Controls of the direct attempts of nested iteration on the pre-adapted mesh of Case 2.

Runs the pre-adapted case of ``case2_singular.py`` (Problem 2, :math:`p = 1.5`, uniform
refinement from the pre-adapted mesh) with variants of the strategy of the article and prints
the Newton iterations on each mesh:

* the strategy of the scripts that reproduce the article (``common.STRATEGY``);
* the limit of 30 iterations of the article for the direct attempts;
* the initial guess with :math:`r_h = 0` on each refined mesh (only :math:`u_h` is copied
  from the previous mesh), which is not the algorithm of the article.

The README of this folder discusses the results, and their output is stored in
``data/article/direct_attempt_controls.txt``. Usage (from ``fem/ngsolve``)::

    python scripts/article/direct_attempt_controls.py > data/article/direct_attempt_controls.txt
"""

import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import STRATEGY  # noqa: E402

import minres_ngsolve.solver as solver_module  # noqa: E402
from minres_ngsolve import SolutionTransfer, combined_strategy, preadapt_mesh, problems, solve  # noqa: E402

P = 1.5
MAX_NDOFS = 200_000


class TransferWithoutResidual(SolutionTransfer):
    """Copies only :math:`u_h` to the refined mesh; the initial guess has :math:`r_h = 0`."""

    def save(self, state):
        super().save(state)
        self.copies[0].vec[:] = 0.0


@contextmanager
def residual_set_to_zero():
    """Inside a ``with`` block, nested iteration starts each refined mesh from :math:`r_h = 0`."""
    saved = solver_module.SolutionTransfer
    solver_module.SolutionTransfer = TransferWithoutResidual
    try:
        yield
    finally:
        solver_module.SolutionTransfer = saved


def run(strategy):
    mesh = preadapt_mesh(problems.liu_yan_singular(P), problems.unit_square_mesh(), P)
    return solve(problems.liu_yan_singular(P, mesh=lambda: mesh), strategy=strategy, max_meshes=20,
                 max_ndofs=MAX_NDOFS)


def report(label, results):
    print(f"{label:<45} N = {results.ndofs}")
    print(f"{'':<45} Newton iterations {results.newton_iterations}, method {results.method}")
    print(f"{'':<45} error on the last mesh {results.error[-1]:.10e}")


if __name__ == "__main__":
    report("strategy of the scripts", run(STRATEGY))
    report("limit of 30 for the direct attempts", run(combined_strategy(max_iterations_direct=30)))
    with residual_set_to_zero():
        report("initial guess with r_h = 0", run(STRATEGY))
