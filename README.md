# minres-nonlinear-pdes

Tutorials and a reusable solver for **residual minimization in discrete dual norms** (MinRes) applied to linear and nonlinear partial differential equations, with test spaces that may be Hilbert or Banach spaces.

The repository rewrites, step by step and with explanations, the codes behind the experiments of the article cited below. Each tutorial adds one idea to the previous one and compares both, so that the reader sees what each change contributes.

> **Status.** The solver is available in an NGSolve and a FEniCSx version, together with tests that check that it reproduces the results of the code used for the article, scripts that recompute the numerical results of the article (see [Reproducing the article](#reproducing-the-article)) and the first eight tutorials of the roadmap. The tutorial in three dimensions is planned.

## The method in a few lines

Given a nonlinear operator $A$ and data $F$, MinRes looks for the discrete solution $u_h$ in a trial space $\mathbb{U}_h$ that makes the residual $F - A(u_h)$ as small as possible in the dual norm of a discrete test space $\mathbb{V}_h$. This leads to a mixed system for $u_h$ and a residual representative $r_h \in \mathbb{V}_h$, where the duality map $J_{p,\mathbb{V}_h}$ of the test space appears. When the test space is a Hilbert space, the duality map is the Riesz map and is linear; when it is a Banach space, such as a space with an $L^p$ norm of the gradient, the duality map is nonlinear. A power of the norm of $r_h$ gives, at no extra cost, an a posteriori error estimator that can drive adaptive mesh refinement.

The guiding example is the $p$-Laplacian,

$$
-\operatorname{div}\left(|\nabla u|^{p-2}\nabla u\right) = f,
$$

but the solver is written so that a different problem only needs its own data: the operator, the norm of the test space, the source, the boundary conditions and the discrete spaces (see [`fem/ngsolve/README.md`](fem/ngsolve/README.md)).

## Structure

The repository is organized first by method and then by library.

| Folder | Content | Status |
| --- | --- | --- |
| [`fem/ngsolve/`](fem/ngsolve) | Finite element tutorials and solver with [NGSolve](https://ngsolve.org) | Solver and tutorials 01 to 08 available |
| [`fem/fenicsx/`](fem/fenicsx) | The same tutorials and solver with [FEniCSx](https://fenicsproject.org) | Solver and tutorials 01 to 08 available |
| [`benchmarks/`](benchmarks) | Reference results that every implementation must reproduce | $p$-Laplacian available |

## Roadmap for the NGSolve tutorials

1. [The problem and the method: the linear case $p = 2$.](fem/ngsolve/notebooks/p_laplacian/01_problem_and_method.ipynb)
2. [Newton's method for a fixed $p$.](fem/ngsolve/notebooks/p_laplacian/02_newton_fixed_p.ipynb)
3. [Continuation in $p$ with a fixed step.](fem/ngsolve/notebooks/p_laplacian/03_fixed_step_continuation.ipynb)
4. [Continuation in $p$ with an adaptive step.](fem/ngsolve/notebooks/p_laplacian/04_adaptive_step_continuation.ipynb)
5. [Nested iteration: starting from the solution on the previous mesh.](fem/ngsolve/notebooks/p_laplacian/05_nested_iteration.ipynb)
6. [The combined strategy.](fem/ngsolve/notebooks/p_laplacian/06_combined_strategy.ipynb)
7. [Comparison of the strategies.](fem/ngsolve/notebooks/p_laplacian/07_strategy_comparison.ipynb)
8. [The error estimator and adaptive refinement.](fem/ngsolve/notebooks/p_laplacian/08_adaptive_refinement.ipynb)
9. Three dimensions.

The FEniCSx tutorials have the same numbering and the same content; see [`fem/fenicsx/notebooks/README.md`](fem/fenicsx/notebooks/README.md).

## Installation

Each library has its own installation instructions, which are kept up to date by its developers: [NGSolve](https://ngsolve.org/installation.html) recommends `pip` on all platforms, and [FEniCSx](https://fenicsproject.org/download/) describes the installation with `conda`, and with `apt` on Debian and Ubuntu. A simple way to obtain `conda` is [Miniforge](https://github.com/conda-forge/miniforge), which uses the conda-forge channel by default. The commands below install the versions with which the results of this repository were obtained.

The NGSolve part needs Python 3.10 or newer. With `pip`:

```bash
git clone https://github.com/jorgeperera/minres-nonlinear-pdes.git
cd minres-nonlinear-pdes/fem/ngsolve
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

With `conda`, use `fem/ngsolve/environment.yml` instead (see [`fem/ngsolve/README.md`](fem/ngsolve/README.md)).

The FEniCSx part is installed with `conda` on Linux and macOS; see [`fem/fenicsx/README.md`](fem/fenicsx/README.md), which also covers Windows.

## Reproducing the article

Two scripts recompute the numerical results of Section 5 of the article (revised version) with the solver of this repository. After installing it as above, run them from `fem/ngsolve`:

```bash
python scripts/article/case1_smooth.py      # Figure 5.1 and Table 5.1
python scripts/article/case2_singular.py    # Figures 5.2 and 5.3 and Table 5.2
```

| Result of the article | Script | Stored data | Output |
| --- | --- | --- | --- |
| Figure 5.1 and Table 5.1: smooth solutions in 2D and 3D, $p = 1.5$ and $3$, uniform refinement | [`case1_smooth.py`](fem/ngsolve/scripts/article/case1_smooth.py) | [`case1_smooth.json`](fem/ngsolve/data/article/case1_smooth.json) | [`figures/article/`](fem/ngsolve/figures/article) |
| Figures 5.2 and 5.3 and Table 5.2: singular source, $p = 1.5$, uniform refinement, pre-adapted initial mesh and adaptive refinement | [`case2_singular.py`](fem/ngsolve/scripts/article/case2_singular.py) | [`case2_singular.json`](fem/ngsolve/data/article/case2_singular.json) | [`figures/article/`](fem/ngsolve/figures/article) |

The figures keep the file names used in the article, and the tables are written to `table1.txt` and `table2.txt`. The stored data, computed with the workflow [`article.yml`](.github/workflows/article.yml) on GitHub Actions, give the same numbers of degrees of freedom and of Newton iterations as Tables 5.1 and 5.2. The settings of the computations and a few remarks on them are in [`fem/ngsolve/scripts/article/README.md`](fem/ngsolve/scripts/article/README.md).

The same scripts are available for the FEniCSx version in [`fem/fenicsx/scripts/article/`](fem/fenicsx/scripts/article), to be run from `fem/fenicsx`, with their results in [`fem/fenicsx/data/article/`](fem/fenicsx/data/article) and [`fem/fenicsx/figures/article/`](fem/fenicsx/figures/article). The results of the article were computed with NGSolve. With FEniCSx the conclusions and the convergence rates are the same, while the numbers differ, mainly because the three-dimensional runs start from different initial meshes and the pre-adaptation and the adaptive refinement produce different meshes; [`fem/fenicsx/scripts/article/README.md`](fem/fenicsx/scripts/article/README.md) compares both versions run by run.

## How to cite

If you use this repository, please cite the article that introduces the method:

> I. Muga, J. Perera, S. Rojas and R. Ruiz-Baier. *A Residual Minimization Approach for Nonlinear Partial Differential Equations Set in Banach Spaces.* arXiv:2604.00341, 2026.

The NGSolve code is based on the original codes written by J. Perera for the article, and it was reorganized and documented with the help of Claude (Anthropic). The FEniCSx version was translated from the NGSolve version with the help of Claude and checked against its results. The method that both versions implement was developed together with I. Muga, S. Rojas and R. Ruiz-Baier in that article.

GitHub's "Cite this repository" button gives the citation of the software itself, taken from [`CITATION.cff`](CITATION.cff). A DOI for each release will be added through Zenodo.

## Funding

The doctoral studies of J. Perera are funded by ANID-Subdirección de Capital Humano/Doctorado Nacional/2025-21250504.

## License

The code is released under the [MIT License](LICENSE).
