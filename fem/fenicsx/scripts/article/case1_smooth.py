"""Case 1 of the article: smooth solutions in 2D and 3D (Figure 5.1 and Table 5.1).

Problem 1 with :math:`x_0 = (-1, -1)` on the unit square and :math:`x_0 = (-1, -1, -1)` on
the unit cube, :math:`p = 1.5` and :math:`p = 3`, uniform refinement and the combined
strategy. In 2D the meshes go up to 66,049 degrees of freedom (7 meshes), in 3D up to
108,849 (4 meshes).

Usage (from ``fem/fenicsx``)::

    python scripts/article/case1_smooth.py            # compute, then plot
    python scripts/article/case1_smooth.py --plot     # plot the stored results only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import FIGURES, STRATEGY, convergence_plot, load, record, save, write_table  # noqa: E402

from minres_fenicsx import problems, solve  # noqa: E402

NAME = "case1_smooth"
EXPONENTS = (1.5, 3.0)
#: No mesh with this number of degrees of freedom or more is computed.
MAX_NDOFS = {2: 200_000, 3: 300_000}


def compute():
    runs = []
    for dimension in (2, 3):
        for p in EXPONENTS:
            results = solve(problems.liu_yan_smooth(p, dimension=dimension), strategy=STRATEGY, max_meshes=20,
                            max_ndofs=MAX_NDOFS[dimension], verbose=True)
            runs.append(record(results, dimension=dimension, p=p))
    save(NAME, runs)


def plot():
    runs = load(NAME)
    for run in runs:
        d = run["dimension"]
        convergence_plot(run, d, FIGURES / f"MinRes_CR_unif_problem_1_{d}D_p_{run['p']:.2f}.pdf")
    # Table 5.1: Newton iterations on each mesh.
    columns = {(run["dimension"], run["p"]): run for run in runs}
    rows = []
    for level in range(max(len(run["ndofs"]) for run in runs)):
        row = []
        for d in (2, 3):
            first = columns[d, EXPONENTS[0]]
            if level < len(first["ndofs"]):
                row += [first["ndofs"][level]] + [columns[d, p]["newton_iterations"][level] for p in EXPONENTS]
            else:
                row += ["-"] * (1 + len(EXPONENTS))
        rows.append(row)
    header = ["N (2D)", "p = 1.5", "p = 3", "N (3D)", "p = 1.5", "p = 3"]
    write_table("table1", header, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", action="store_true", help="only plot the stored results")
    arguments = parser.parse_args()
    if not arguments.plot:
        compute()
    plot()
