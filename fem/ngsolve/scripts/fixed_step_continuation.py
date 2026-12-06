"""Runs of the continuation in p with a fixed step, shown in notebook 03.

For each problem, target exponent, Jacobian and step size, the p-Laplacian is solved on five
uniformly refined meshes. On every mesh the continuation starts again at p = 2. The results
are written to ``data/p_laplacian/fixed_step_continuation.json``.

Usage (from ``fem/ngsolve``)::

    python scripts/fixed_step_continuation.py [--workers 4]
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

PROBLEMS = {"Problem 1": "liu_yan_smooth", "Problem 2": "liu_yan_singular"}
EXPONENTS = (1.5, 3.0, 1.1, 10.0)
JACOBIANS = ("symmetric", "exact")
STEPS = (0.1, 0.25, 0.5)
MESHES = 5
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "p_laplacian" / "fixed_step_continuation.json"


def run(case):
    import ngsolve as ngs

    from minres_ngsolve import (
        Continuation,
        ContinuationSettings,
        NewtonSettings,
        problems,
        solve,
    )

    ngs.SetNumThreads(1)
    name, p, jacobian, step = case
    problem = getattr(problems, PROBLEMS[name])(p)
    strategy = Continuation(ContinuationSettings(step=step, adaptive_step=False), NewtonSettings(jacobian=jacobian))
    results = solve(problem, strategy=strategy, max_meshes=MESHES)
    return {
        "problem": name,
        "p": p,
        "jacobian": jacobian,
        "step": step,
        "ndofs": results.ndofs,
        "newton_iterations": results.newton_iterations,
        "converged": results.converged,
        "path": [[list(entry) for entry in path] for path in results.path],
        "error": results.error,
        "estimator": results.estimator,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    cases = list(itertools.product(PROBLEMS, EXPONENTS, JACOBIANS, STEPS))
    with Pool(arguments.workers) as pool:
        runs = []
        for result in pool.imap_unordered(run, cases):
            runs.append(result)
            print(result["problem"], result["p"], result["jacobian"], result["step"], result["newton_iterations"],
                  flush=True)
    order = {case: index for index, case in enumerate(cases)}
    runs.sort(key=lambda r: order[r["problem"], r["p"], r["jacobian"], r["step"]])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"meshes": MESHES, "runs": runs}, indent=1) + "\n")
    print("written", OUTPUT)


if __name__ == "__main__":
    main()
