"""Runs of all the strategies on the same meshes, shown in notebook 07.

Five strategies, each on six meshes with uniform refinement:

* "fixed step": the continuation in p from 2 on every mesh, step 0.1, failures ignored;
* "step reduction": the continuation on every mesh, step 0.1, halved after a failure;
* "nested": nested iteration with no fallback;
* "combined": nested iteration with the continuation with step reduction as fallback;
* "combined + homotopy": the same, with a Newton homotopy before the fallback.

Nested iteration uses direct attempts of at most 30 Newton iterations, as in the article,
and the continuation with step reduction on the first mesh. Each run records the Newton
iterations and the wall-clock time per mesh (one thread per run). The results are written to
``data/p_laplacian/strategy_comparison.json``.

Usage (from ``fem/ngsolve``)::

    python scripts/strategy_comparison.py [--workers 4]
"""

import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

PROBLEMS = {"Problem 1": "liu_yan_smooth", "Problem 2": "liu_yan_singular"}
EXPONENTS = (1.5, 3.0, 1.1, 10.0, 20.0, 1.01)
JACOBIANS = ("symmetric", "exact")
STRATEGIES = ("fixed step", "step reduction", "nested", "combined", "combined + homotopy")
MESHES = 6
MAX_ITERATIONS_DIRECT = 30
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "p_laplacian" / "strategy_comparison.json"


def cases():
    """(strategy, problem, p, jacobian)."""
    yield from itertools.product(STRATEGIES, PROBLEMS, EXPONENTS, JACOBIANS)


def build_strategy(name, newton):
    from minres_ngsolve import (
        Continuation,
        ContinuationSettings,
        HomotopySettings,
        NestedIteration,
    )

    if name == "fixed step":
        return Continuation(ContinuationSettings(reduce_step=False), newton)
    if name == "step reduction":
        return Continuation(newton=newton)
    fallback = None if name == "nested" else Continuation(newton=newton)
    homotopy = HomotopySettings() if name == "combined + homotopy" else None
    return NestedIteration(first_mesh=Continuation(newton=newton), fallback=fallback, newton=newton,
                           max_iterations_direct=MAX_ITERATIONS_DIRECT, homotopy=homotopy)


class Timer:
    """Wraps a strategy and records the wall-clock time of each mesh."""

    def __init__(self, strategy):
        self.strategy = strategy
        self.uses_previous_solution = strategy.uses_previous_solution
        self.seconds = []

    def solve(self, system, state, initial_guess=None):
        start = time.perf_counter()
        outcome = self.strategy.solve(system, state, initial_guess)
        self.seconds.append(time.perf_counter() - start)
        return outcome


def run(case):
    import ngsolve as ngs

    from minres_ngsolve import NewtonSettings, problems, solve

    ngs.SetNumThreads(1)
    strategy_name, name, p, jacobian = case
    timer = Timer(build_strategy(strategy_name, NewtonSettings(jacobian=jacobian)))
    results = solve(getattr(problems, PROBLEMS[name])(p), strategy=timer, max_meshes=MESHES)
    return {
        "strategy": strategy_name,
        "problem": name,
        "p": p,
        "jacobian": jacobian,
        "ndofs": results.ndofs,
        "newton_iterations": results.newton_iterations,
        "converged": results.converged,
        "method": results.method,
        "seconds": timer.seconds,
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
            print(result["strategy"], result["problem"], result["p"], result["jacobian"], result["newton_iterations"],
                  result["converged"], flush=True)
    order = {case: index for index, case in enumerate(all_cases)}
    runs.sort(key=lambda r: order[r["strategy"], r["problem"], r["p"], r["jacobian"]])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"meshes": MESHES, "workers": arguments.workers, "runs": runs}, indent=1) + "\n")
    print("written", OUTPUT)


if __name__ == "__main__":
    main()
