# MinRes with FEniCSx

Tutorials and solver for residual minimization in discrete dual norms written with [FEniCSx](https://fenicsproject.org) (`dolfinx`). They are the counterpart of the NGSolve version in [`../ngsolve/`](../ngsolve), with the same numbering of tutorials, the same text wherever it does not depend on the library, and the same structure of the solver, so that each part of one code can be found in the same place in the other. Each version uses the commands of its library with their default settings, except where a default fails. The results of both versions therefore differ slightly, and the appendix [`A_library_comparison.ipynb`](notebooks/p_laplacian/A_library_comparison.ipynb) explains where and why.

## Contents

| Folder | Content |
| --- | --- |
| `minres_fenicsx/` | The solver, imported by the tutorials |
| `notebooks/` | The tutorials; see [`notebooks/README.md`](notebooks/README.md) |
| `scripts/` | Long runs from the command line, and in `scripts/article/` the scripts that recompute the results of the article; see [`scripts/README.md`](scripts/README.md) |
| `data/` | Precomputed results of the long runs, read by the notebooks |
| `tests/` | Automatic checks, including the comparison with the reference results of NGSolve |

## Installation

All results are obtained with dolfinx 0.11.0, which is pinned in `environment.yml`. FEniCSx is installed with `conda` (or `mamba`), since it is not distributed through `pip`:

```bash
cd fem/fenicsx
conda env create -f environment.yml
conda activate minres-fenicsx
pip install -e .
pytest
```

The general instructions, and other ways to install FEniCSx, are on the [download page of FEniCSx](https://fenicsproject.org/download/). If `conda` is not installed, [Miniforge](https://github.com/conda-forge/miniforge) provides it. The file `environment.yml` requests MPICH, which conda-forge provides for Linux and macOS but not for Windows. On Windows, use WSL (Windows Subsystem for Linux) with the Linux installer of Miniforge, as the Miniforge page indicates, and then the commands above.

The solver runs on a single process.

## The solver

The package `minres_fenicsx` has the same two layers as `minres_ngsolve`. The problem layer describes one PDE; the algorithm layer solves any problem written with that interface.

| Module | Layer | Content |
| --- | --- | --- |
| `problem.py` | problem | `Problem`, the interface that a new PDE implements, and `ParameterConstants`, the parameters as UFL constants |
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
from minres_fenicsx import solve, problems

results = solve(problems.liu_yan_smooth(p=1.5), max_meshes=4, verbose=True)
```

The forms are written in UFL, and the parameters of the problem, such as $`p`$, enter them as `dolfinx.fem.Constant` objects. Hence the forms are compiled once per mesh, and a continuation in $`p`$ only changes the value of a constant.

## Differences with the NGSolve implementation

The two versions follow the same theory and the same algorithms, with the same parameters of the method. The only exception is the limit of the direct attempts in the scripts that reproduce the article, 50 Newton iterations instead of 30, explained in [`scripts/article/README.md`](scripts/article/README.md). The table lists the steps that each version leaves to its library.

| Step | NGSolve | FEniCSx |
| --- | --- | --- |
| Boundary values $`g_h`$ | `Set`, default: at each boundary vertex, the average of the local $`L^2`$-projections of $`g`$ on the adjacent boundary edges | `interpolate`, default: the value of $`g`$ at each boundary vertex |
| Quadrature | default: a rule of degree 2 for elements of degree 1 | default: a rule whose degree is estimated from the integrand (7 for the load $`(f, v_h)`$) |
| Direct solver | `Inverse`, default (UMFPACK) | UMFPACK through PETSc, **imposed**: the default LU factorization of PETSc stops when a pivot is smaller than $`2.2\cdot 10^{-14}`$ in absolute value |
| Copy of $`r_h`$ before a refinement (nested iteration) | `Set`, default: at each vertex, the average of the values of $`r_h`$ on the adjacent elements | the same average, **imposed** (`transfer.py`): `interpolate` keeps the value on one element, a worse initial guess |
| Refinement of marked elements (adaptivity) | `Refine`, default: bisection | `refine`, default: Plaza's algorithm |
| Error and estimator | interpolant of degree 8 and rule of degree 10, **imposed** | the same, **imposed** |

The uniform refinements of both libraries produce the same meshes. The boundary values and the quadrature change the discrete problem slightly, and with it the numbers of Newton iterations. The appendix [`A_library_comparison.ipynb`](notebooks/p_laplacian/A_library_comparison.ipynb) shows the failure of each default that is replaced, its cause and the effect of the imposed setting, and compares the stored results of both versions run by run.

The tests in `tests/test_ngsolve_choices.py` replace the boundary values and the quadrature of the load by those of NGSolve (`tests/conftest.py`) and compare the results with `benchmarks/p_laplacian/formulation1_reference.json`, computed with NGSolve. In the 22 runs with uniform refinement (continuation, the combined strategy with and without homotopy, the exact Jacobian, the componentwise norm and $`p`$ from 1.1 to 6), the numbers of degrees of freedom and of Newton iterations are equal on every mesh, and the estimators agree to $`3\cdot 10^{-14}`$ or better. The errors agree to $`2\cdot 10^{-3}`$ or better. This remaining difference comes from the computation of the error, since the two libraries interpolate the exact solution into polynomials of degree 8 in different ways and use different quadrature rules of degree 10. With adaptive refinement, the first five meshes have the same numbers of degrees of freedom in both versions; later meshes separate, because the two libraries refine the marked elements in different ways.
