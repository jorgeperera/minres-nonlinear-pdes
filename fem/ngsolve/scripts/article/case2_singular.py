"""Case 2 of the article: singular right-hand side with p = 1.5 in 2D (Figures 5.2 and 5.3,
Table 5.2).

Problem 2, :math:`x_0 = (0, 0)`, with three meshing strategies and the combined strategy:

* uniform refinement from the coarse initial mesh (Figure 5.2, left);
* uniform refinement from a pre-adapted initial mesh (Figure 5.2, center, and Table 5.2), see
  :mod:`minres_ngsolve.preadaptation`;
* adaptive refinement from the coarse initial mesh, with Dörfler marking, :math:`\\theta = 0.5`,
  applied to the contributions :math:`\\int_T |\\nabla r_h|^p` of the elements (Figure 5.2,
  right, Figure 5.3 and Table 5.2).

No mesh with 200,000 degrees of freedom or more is computed.

Usage (from ``fem/ngsolve``)::

    python scripts/article/case2_singular.py            # compute, then plot
    python scripts/article/case2_singular.py --plot     # plot without recomputing the runs

With ``--plot`` the runs are read from the stored data; only the adaptive meshes of
Figure 5.3, which are not stored, are recomputed (a few seconds).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    FIGURES,
    STRATEGY,
    convergence_plot,
    load,
    mesh_plot,
    record,
    save,
    write_table,
)

from minres_ngsolve import Adaptive, DorflerMarking, preadapt_mesh, problems, solve  # noqa: E402

NAME = "case2_singular"
P = 1.5
MAX_NDOFS = 200_000
ADAPTIVE = Adaptive(DorflerMarking(theta=0.5))
#: Adaptive steps shown in Figure 5.3.
MESH_STEPS = (0, 4, 8)


def compute():
    runs = []
    results = solve(problems.liu_yan_singular(P), strategy=STRATEGY, max_meshes=20, max_ndofs=MAX_NDOFS,
                    verbose=True)
    runs.append(record(results, p=P, meshes="uniform"))

    mesh = preadapt_mesh(problems.liu_yan_singular(P), problems.unit_square_mesh(), P)
    results = solve(problems.liu_yan_singular(P, mesh=lambda: mesh), strategy=STRATEGY, max_meshes=20,
                    max_ndofs=MAX_NDOFS, verbose=True)
    runs.append(record(results, p=P, meshes="pre-adapted"))

    results = solve(problems.liu_yan_singular(P), strategy=STRATEGY, refinement=ADAPTIVE, max_meshes=100,
                    max_ndofs=MAX_NDOFS, verbose=True)
    runs.append(record(results, p=P, meshes="adaptive"))
    save(NAME, runs)


def plot():
    runs = {run["meshes"]: run for run in load(NAME)}
    suffix = {"uniform": "unif_problem_2_2D_p_1.50", "pre-adapted": "unif_problem_2_2D_p_1.50_preadapted",
              "adaptive": "adap_Dorfler_0.5_problem_2_2D_p_1.50"}
    for meshes, run in runs.items():
        convergence_plot(run, 2, FIGURES / f"MinRes_CR_{suffix[meshes]}.pdf")

    # Figure 5.3: the adaptive meshes after 0, 4 and 8 refinements (recomputed, up to that step).
    for step in MESH_STEPS:
        results = solve(problems.liu_yan_singular(P), strategy=STRATEGY, refinement=ADAPTIVE, max_meshes=step + 1)
        mesh_plot(results.mesh, FIGURES / f"Mesh_CR_adap_Dorfler_0.5_problem_2_2D_p_1.5_ref_{step}.pdf")

    # Table 5.2: Newton iterations on each mesh; for the adaptive refinement, every other step
    # and the last one.
    pre, adaptive = runs["pre-adapted"], runs["adaptive"]
    steps = list(range(0, len(adaptive["ndofs"]), 2))
    if steps[-1] != len(adaptive["ndofs"]) - 1:
        steps.append(len(adaptive["ndofs"]) - 1)
    rows = []
    for row in range(max(len(pre["ndofs"]), len(steps))):
        left = [pre["ndofs"][row], pre["newton_iterations"][row]] if row < len(pre["ndofs"]) else ["-", "-"]
        right = [adaptive["ndofs"][steps[row]], adaptive["newton_iterations"][steps[row]]] \
            if row < len(steps) else ["-", "-"]
        rows.append(left + right)
    header = ["N (pre-adapted)", "Newton iterations", "N (adaptive)", "Newton iterations"]
    write_table("table2", header, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", action="store_true", help="plot the stored runs (the meshes of Figure 5.3 are recomputed)")
    arguments = parser.parse_args()
    if not arguments.plot:
        compute()
    plot()
