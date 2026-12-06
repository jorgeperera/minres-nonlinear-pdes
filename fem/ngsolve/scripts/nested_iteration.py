"""Runs of nested iteration, shown in notebook 05.

On the first mesh the continuation in p with an adaptive step computes the solution. On
every other mesh Newton's method starts directly at the target exponent from the solution
on the previous mesh, with no fallback. The continuation on every mesh is also run, for
comparison. The results are written to ``data/p_laplacian/nested_iteration.json``.

Usage (from ``fem/ngsolve``)::

    python scripts/nested_iteration.py [--workers 4]
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

PROBLEMS = {"Problem 1": "liu_yan_smooth", "Problem 2": "liu_yan_singular"}
EXPONENTS = (1.5, 3.0, 1.1, 10.0, 20.0)
JACOBIANS = ("symmetric", "exact")
MESHES = 6
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "p_laplacian" / "nested_iteration.json"


def cases():
    """(strategy, problem, p, jacobian, max_iterations_direct)."""
    for name, p, jacobian in itertools.product(PROBLEMS, EXPONENTS, JACOBIANS):
        yield ("continuation", name, p, jacobian, None)
        for limit in (20, 500):
            yield ("nested", name, p, jacobian, limit)


def run(case):
    import ngsolve as ngs

    from minres_ngsolve import (
        Continuation,
        NestedIteration,
        NewtonSettings,
        problems,
        solve,
    )

    ngs.SetNumThreads(1)
    strategy_name, name, p, jacobian, limit = case
    newton = NewtonSettings(jacobian=jacobian)
    if strategy_name == "continuation":
        strategy = Continuation(newton=newton)
    else:
        strategy = NestedIteration(first_mesh=Continuation(newton=newton), newton=newton,
                                   max_iterations_direct=limit)
    results = solve(getattr(problems, PROBLEMS[name])(p), strategy=strategy, max_meshes=MESHES)
    return {
        "strategy": strategy_name,
        "problem": name,
        "p": p,
        "jacobian": jacobian,
        "max_iterations_direct": limit,
        "ndofs": results.ndofs,
        "newton_iterations": results.newton_iterations,
        "converged": results.converged,
        "method": results.method,
        "error": results.error,
        "estimator": results.estimator,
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
            print(result["strategy"], result["problem"], result["p"], result["jacobian"],
                  result["max_iterations_direct"], result["newton_iterations"], result["converged"], flush=True)
    order = {case: index for index, case in enumerate(all_cases)}
    runs.sort(key=lambda r: order[r["strategy"], r["problem"], r["p"], r["jacobian"], r["max_iterations_direct"]])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"meshes": MESHES, "runs": runs}, indent=1) + "\n")
    print("written", OUTPUT)


if __name__ == "__main__":
    main()
