# Tutorials

The tutorials are Jupyter notebooks, with the same numbering and content as those of the [NGSolve implementation](../../ngsolve/notebooks/README.md). Each one adds a single idea to the previous one. The appendix compares the results of both versions and explains their differences. They run in a few minutes on a laptop, and GitHub shows them with their results, so they can also be read without running them.

## The $`p`$-Laplacian

| Notebook | Idea |
| --- | --- |
| [01. The problem and the method](p_laplacian/01_problem_and_method.ipynb) | MinRes in a discrete dual norm, the mixed formulation and the estimator, with the linear case $`p = 2`$ |
| [02. Newton's method for a fixed $`p`$ ](p_laplacian/02_newton_fixed_p.ipynb) | Damped Newton method, symmetric and exact Jacobians, and where Newton started from $`p = 2`$ fails |
| [03. Continuation in $`p`$ with a fixed step](p_laplacian/03_fixed_step_continuation.ipynb) | Moving $`p`$ from 2 to its target value in steps of fixed size, each solution being the initial guess for the next |
| [04. Continuation in $`p`$ with step reduction after a failure](p_laplacian/04_step_reduction_continuation.ipynb) | Halving the step after a failure of Newton's method, the exponents $`p = 1.01`$ and $`20`$, and the regularization $`\kappa`$ |
| [05. Nested iteration](p_laplacian/05_nested_iteration.ipynb) | Starting Newton's method from the solution on the previous mesh, the transfer of $`r_h`$, when the direct attempt fails, and the regularization $`\kappa`$ for $`p`$ close to 1 |
| [06. The combined strategy](p_laplacian/06_combined_strategy.ipynb) | The Newton homotopy, the continuation as fallback after a failed direct attempt, and when each pays off |
| [07. Comparison of the strategies](p_laplacian/07_strategy_comparison.ipynb) | The five strategies on both problems: Newton iterations, time, and the cases each one solves |
| [08. The error estimator and adaptive refinement](p_laplacian/08_adaptive_refinement.ipynb) | The local contributions to the estimator, Dörfler's and the maximum marking, uniform and adaptive refinement for a singular source, and the pre-adapted initial mesh |
| [A. Comparison of the NGSolve and FEniCSx versions](p_laplacian/A_library_comparison.ipynb) | Appendix, not needed to follow the tutorials: the settings taken from each library, where the results of the two versions differ, and why |

## Running the notebooks

After installing the environment as described in [`../README.md`](../README.md):

```bash
cd fem/fenicsx/notebooks
jupyter lab
```
