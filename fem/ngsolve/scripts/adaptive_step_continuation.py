"""Runs of the continuation in p with an adaptive step, shown in notebook 04.

The p-Laplacian is solved on five uniformly refined meshes, starting the continuation again
at p = 2 on every mesh. After a failed Newton solve the step is halved (at most three times
in a row) and Newton restarts from the last converged exponent. The runs are grouped in
experiments, and the results are written to
``data/p_laplacian/adaptive_step_continuation.json``.

Usage (from ``fem/ngsolve``)::

    python scripts/adaptive_step_continuation.py [--workers 4]
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

PROBLEMS = {"Problem 1": "liu_yan_smooth", "Problem 2": "liu_yan_singular"}
JACOBIANS = ("symmetric", "exact")
MESHES = 5
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "p_laplacian" / "adaptive_step_continuation.json"


def cases():
    """(experiment, problem, p, jacobian, step, max_newton_iterations, kappa), where kappa
    ``None`` is the regularization of the article (10^-30 for p < 2, none for p >= 2)."""
    for name, p, jacobian, step, budget in itertools.product(
            PROBLEMS, (1.1, 10.0, 1.01, 20.0), JACOBIANS, (0.1, 0.5), (500, 20)):
        yield ("exponents", name, p, jacobian, step, budget, None)
    for name, p, jacobian, kappa in itertools.product(
            PROBLEMS, (1.5, 1.2, 1.1), JACOBIANS, (1e-30, 1e-12, 1e-8, 1e-4)):
        yield ("regularization", name, p, jacobian, 0.1, 500, kappa)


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
    experiment, name, p, jacobian, step, budget, kappa = case
    problem = getattr(problems, PROBLEMS[name])(p, regularization=kappa)
    strategy = Continuation(ContinuationSettings(step=step, adaptive_step=True),
                            NewtonSettings(jacobian=jacobian, max_iterations=budget))
    results = solve(problem, strategy=strategy, max_meshes=MESHES)
    return {
        "experiment": experiment,
        "problem": name,
        "p": p,
        "jacobian": jacobian,
        "step": step,
        "max_newton_iterations": budget,
        "kappa": kappa,
        "ndofs": results.ndofs,
        "newton_iterations": results.newton_iterations,
        "converged": results.converged,
        "path": [[list(entry) for entry in path] for path in results.path],
        "error": results.error,
        "estimator": results.estimator,
        "residual_norm": results.residual_norm,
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
            print(result["experiment"], result["problem"], result["p"], result["jacobian"], result["step"],
                  result["max_newton_iterations"], result["kappa"], result["newton_iterations"],
                  result["converged"], flush=True)
    order = {case: index for index, case in enumerate(all_cases)}
    runs.sort(key=lambda r: order[r["experiment"], r["problem"], r["p"], r["jacobian"], r["step"],
                                  r["max_newton_iterations"], r["kappa"]])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"meshes": MESHES, "runs": runs}, indent=1) + "\n")
    print("written", OUTPUT)


if __name__ == "__main__":
    main()
