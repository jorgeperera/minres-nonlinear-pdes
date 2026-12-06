"""Runs of nested iteration with several values of the regularization, shown in notebook 05.

For p = 1.2 and p = 1.1, both problems and both Jacobians, nested iteration with direct
attempts of at most 150 Newton iterations is run on six meshes with the regularization
kappa between 10^-30 and 10^-4. On the first mesh the continuation in p with an adaptive
step computes the solution. The results are written to
``data/p_laplacian/regularization.json``.

Usage (from ``fem/ngsolve``)::

    python scripts/regularization.py [--workers 4]
"""

import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

PROBLEMS = {"Problem 1": "liu_yan_smooth", "Problem 2": "liu_yan_singular"}
EXPONENTS = (1.2, 1.1)
JACOBIANS = ("symmetric", "exact")
KAPPAS = (1e-30, 1e-28, 1e-26, 1e-24, 1e-22, 1e-20, 1e-18, 1e-16, 1e-14, 1e-12, 1e-8, 1e-4)
MESHES = 6
MAX_ITERATIONS_DIRECT = 150
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "p_laplacian" / "regularization.json"


def cases():
    """(problem, p, jacobian, kappa)."""
    yield from itertools.product(PROBLEMS, EXPONENTS, JACOBIANS, KAPPAS)


def run(case):
    import ngsolve as ngs

    from minres_ngsolve import Continuation, NestedIteration, NewtonSettings, problems, solve

    ngs.SetNumThreads(1)
    name, p, jacobian, kappa = case
    newton = NewtonSettings(jacobian=jacobian)
    strategy = NestedIteration(first_mesh=Continuation(newton=newton), newton=newton,
                               max_iterations_direct=MAX_ITERATIONS_DIRECT)
    start = time.perf_counter()
    results = solve(getattr(problems, PROBLEMS[name])(p, regularization=kappa), strategy=strategy, max_meshes=MESHES)
    return {
        "problem": name,
        "p": p,
        "jacobian": jacobian,
        "kappa": kappa,
        "ndofs": results.ndofs,
        "newton_iterations": results.newton_iterations,
        "converged": results.converged,
        "method": results.method,
        "error": results.error,
        "estimator": results.estimator,
        "residual_norm": results.residual_norm,
        "seconds": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    all_cases = list(cases())
    with Pool(arguments.workers) as pool:
        runs = []
        for result in pool.imap_unordered(run, all_cases):
            runs.append(result)
            print(result["problem"], result["p"], result["jacobian"], result["kappa"], result["newton_iterations"],
                  result["converged"], flush=True)
    order = {case: index for index, case in enumerate(all_cases)}
    runs.sort(key=lambda r: order[r["problem"], r["p"], r["jacobian"], r["kappa"]])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"meshes": MESHES, "runs": runs}, indent=1) + "\n")
    print("written", OUTPUT)


if __name__ == "__main__":
    main()
