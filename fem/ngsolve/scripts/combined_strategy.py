"""Runs of the combined strategy and of the Newton homotopy, shown in notebook 06.

On the first mesh the continuation in p with an adaptive step computes the solution. On
every other mesh Newton's method starts directly at the target exponent from the solution
on the previous mesh, at most 20 iterations. If this direct attempt fails, the variants try

* "fallback": the continuation from p = 2 on the current mesh (the combined strategy),
* "homotopy": the Newton homotopy from the transferred solution, with no fallback,
* "homotopy + fallback": the homotopy and, if it fails, the continuation.

The results are written to ``data/p_laplacian/combined_strategy.json``.

Usage (from ``fem/ngsolve``)::

    python scripts/combined_strategy.py [--workers 4]
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

PROBLEMS = {"Problem 1": "liu_yan_smooth", "Problem 2": "liu_yan_singular"}
EXPONENTS = (1.1, 10.0, 20.0, 1.01)
JACOBIANS = ("symmetric", "exact")
VARIANTS = ("fallback", "homotopy", "homotopy + fallback")
MESHES = 6
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "p_laplacian" / "combined_strategy.json"


def cases():
    """(variant, problem, p, jacobian)."""
    yield from itertools.product(VARIANTS, PROBLEMS, EXPONENTS, JACOBIANS)


def run(case):
    import ngsolve as ngs

    from minres_ngsolve import (
        Continuation,
        HomotopySettings,
        NestedIteration,
        NewtonSettings,
        problems,
        solve,
    )

    ngs.SetNumThreads(1)
    variant, name, p, jacobian = case
    newton = NewtonSettings(jacobian=jacobian)
    strategy = NestedIteration(
        first_mesh=Continuation(newton=newton),
        fallback=Continuation(newton=newton) if "fallback" in variant else None,
        newton=newton,
        max_iterations_direct=20,
        homotopy=HomotopySettings() if "homotopy" in variant else None,
    )
    results = solve(getattr(problems, PROBLEMS[name])(p), strategy=strategy, max_meshes=MESHES)
    return {
        "variant": variant,
        "problem": name,
        "p": p,
        "jacobian": jacobian,
        "ndofs": results.ndofs,
        "newton_iterations": results.newton_iterations,
        "converged": results.converged,
        "method": results.method,
        "path": [[list(entry) for entry in path] for path in results.path],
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
            print(result["variant"], result["problem"], result["p"], result["jacobian"], result["newton_iterations"],
                  result["method"], result["converged"], flush=True)
    order = {case: index for index, case in enumerate(all_cases)}
    runs.sort(key=lambda r: order[r["variant"], r["problem"], r["p"], r["jacobian"]])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"meshes": MESHES, "runs": runs}, indent=1) + "\n")
    print("written", OUTPUT)


if __name__ == "__main__":
    main()
