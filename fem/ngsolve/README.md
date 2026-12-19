# MinRes with NGSolve

Tutorials and solver for residual minimization in discrete dual norms written with [NGSolve](https://ngsolve.org). The code used for the article was also written with NGSolve, and the reference results in [`../../benchmarks/`](../../benchmarks) come from it.

## Contents

| Folder | Content |
| --- | --- |
| `minres_ngsolve/` | The solver, imported by the tutorials |
| `notebooks/` | The tutorials, in the order of the roadmap in the [main README](../../README.md); see [`notebooks/README.md`](notebooks/README.md) |
| `scripts/` | Long runs from the command line, and in `scripts/article/` the scripts that recompute the results of the article; see [`scripts/README.md`](scripts/README.md) |
| `data/` | Precomputed results of the long runs, read by the notebooks |
| `tests/` | Automatic checks |

## Installation

All results are obtained with NGSolve 6.2.2608, which is pinned in `requirements.txt`. The general instructions, and other ways to install NGSolve, are on the [installation page of NGSolve](https://ngsolve.org/installation.html).

With `pip` (Python 3.10 or newer):

```bash
cd fem/ngsolve
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

With `conda`:

```bash
cd fem/ngsolve
conda env create -f environment.yml
conda activate minres-ngsolve
pip install -e .
```

## The solver

The package `minres_ngsolve` has two layers. The problem layer describes one PDE; the algorithm layer solves any problem written with that interface.

| Module | Layer | Content |
| --- | --- | --- |
| `problem.py` | problem | `Problem`, the interface that a new PDE implements |
| `problems/` | problem | Concrete problems: the $`p`$-Laplacian and the test cases of the article |
| `norms.py` | problem | `GradientNorm`, the norm of the test space with its duality map, and the error estimator |
| `formulations.py` | algorithm | The discrete spaces (Formulation 1: continuous $`\mathbb{P}_1`$ trial space, Crouzeix–Raviart test space) |
| `system.py` | algorithm | `MinResSystem`, the residual and the Jacobian of the mixed system |
| `newton.py` | algorithm | Damped Newton's method with a backtracking line search |
| `strategies.py` | algorithm | How Newton is started on each mesh: `Direct`, `Continuation`, `NestedIteration`, `combined_strategy` |
| `transfer.py` | algorithm | Transfer of the solution to the refined mesh, for nested iteration |
| `refinement.py` | algorithm | Uniform and adaptive refinement (Dörfler and maximum marking) |
| `preadaptation.py` | algorithm | `preadapt_mesh`, the pre-adapted initial mesh of the article for a singular source |
| `solver.py` | algorithm | `solve`, the loop over meshes, and `Results` |
| `reporting.py` | — | Tables, convergence rates and figures used by the notebooks |

Solving Problem 1 of the article with $`p = 1.5`$ on four uniformly refined meshes:

```python
from minres_ngsolve import solve, problems

results = solve(problems.liu_yan_smooth(p=1.5), max_meshes=4, verbose=True)
```

```text
mesh 0: 25 dofs, 20 Newton iterations (continuation), estimator 6.1394e-02 error 7.5056e-02
mesh 1: 81 dofs, 8 Newton iterations (direct), estimator 3.1336e-02 error 3.8036e-02
mesh 2: 289 dofs, 8 Newton iterations (direct), estimator 1.5785e-02 error 1.9043e-02
mesh 3: 1089 dofs, 8 Newton iterations (direct), estimator 7.9073e-03 error 9.5171e-03
```

On the first mesh the default strategy follows $`p`$ from 2 to 1.5; on the next meshes it starts Newton from the solution on the previous mesh. Other strategies and adaptive refinement are chosen with the arguments `strategy` and `refinement` of `solve`.

### A new problem

A new PDE only needs a subclass of `Problem` with its operator, the derivative of the operator, the source, the norms and the initial mesh. For instance, the semilinear problem $`-\Delta u + u^3 = f`$ with a Hilbert test space:

```python
import math
import ngsolve as ngs
from minres_ngsolve import GradientNorm, Problem, problems, solve

exact = ngs.sin(math.pi * ngs.x) * ngs.sin(math.pi * ngs.y)
source = 2 * math.pi**2 * exact + exact**3          # f = -Δu + u³


class Semilinear(Problem):
    """-Δu + u³ = f in the unit square, u = 0 on the boundary."""

    def __init__(self):
        self.parameters = {}
        self.test_norm = GradientNorm(exponent=2)     # norm of the gradient in L²
        self.trial_norm = GradientNorm(exponent=2)

    def initial_mesh(self):
        return problems.unit_square_mesh()

    def operator(self, u, v, parameters):
        return (ngs.grad(u) * ngs.grad(v) + u**3 * v) * ngs.dx

    def operator_derivative(self, u, du, v, parameters):
        return (ngs.grad(du) * ngs.grad(v) + 3 * u**2 * du * v) * ngs.dx

    def load(self, v):
        return source * v * ngs.dx(bonus_intorder=4)

    def exact_solution(self):
        return exact


results = solve(Semilinear(), max_meshes=4)
```

This problem has no continuation parameter, so on the first mesh Newton starts from the function that is zero in the interior and equal to the boundary values on the boundary, and on the next meshes from the previous solution. Nonzero boundary values are given by `dirichlet_data`, a parameter such as the exponent of the $`p`$-Laplacian goes into `parameters`, and a parameter along which the problem becomes easy (for instance linear) goes into `continuation`. The test norm may be a Banach norm, such as `GradientNorm(exponent=3)`; the duality map is then nonlinear, and the solver handles it in the same way.

## Tests

```bash
pytest
```

| File | What it checks |
| --- | --- |
| `tests/test_environment.py` | NGSolve works: a Poisson problem converges at the expected rate |
| `tests/test_regression.py` | The solver reproduces the results of the code used for the article, stored in [`benchmarks/p_laplacian/`](../../benchmarks/p_laplacian): same number of degrees of freedom and Newton iterations on every mesh, and the same errors and estimators up to a relative tolerance of $`10^{-8}`$ |
| `tests/test_article.py` | The numbers reported in the article for the pre-adapted mesh, the problem in three dimensions and adaptive refinement, with the combined strategy of the article scripts |
| `tests/test_strategies.py` | Properties of the strategies: the linear case needs no Newton iteration, the continuation ends exactly at the target value, the fallback restarts the continuation |
| `tests/test_general_problems.py` | Problems other than the $`p`$-Laplacian: a semilinear problem with a Hilbert test space, and the Poisson problem with a Banach test space |

The whole suite takes about one minute.
