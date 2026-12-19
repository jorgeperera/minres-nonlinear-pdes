# Reproducing the article

These scripts recompute the numerical results of Section 5 of the revised version of the article
(I. Muga, J. Perera, S. Rojas and R. Ruiz-Baier, *A residual minimization approach for nonlinear
partial differential equations set in Banach spaces*, arXiv:2604.00341) with the module
`minres_ngsolve`: Formulation 1, the Euclidean norm of the gradient, the regularization
$`\kappa = 10^{-30}`$ for $`p < 2`$ and none for $`p \ge 2`$, Newton's tolerance $`10^{-10}`$ and the
combined strategy with direct attempts of at most 30 Newton iterations.

| Result | Script | Data | Output |
|---|---|---|---|
| Figure 5.1 and Table 5.1 (Case 1, smooth solutions in 2D and 3D) | [`case1_smooth.py`](case1_smooth.py) | [`data/article/case1_smooth.json`](../../data/article/case1_smooth.json) | `figures/article/MinRes_CR_unif_problem_1_*.pdf`, `figures/article/table1.txt` |
| Figures 5.2 and 5.3 and Table 5.2 (Case 2, singular source) | [`case2_singular.py`](case2_singular.py) | [`data/article/case2_singular.json`](../../data/article/case2_singular.json) | `figures/article/MinRes_CR_*_problem_2_*.pdf`, `figures/article/Mesh_CR_*.pdf`, `figures/article/table2.txt` |

Run them from `fem/ngsolve`:

```bash
python scripts/article/case1_smooth.py      # compute (a few minutes), then plot
python scripts/article/case2_singular.py
python scripts/article/case2_singular.py --plot   # plot the stored data (recomputes only the meshes of Fig. 5.3)
```

The workflow [`.github/workflows/article.yml`](../../../../.github/workflows/article.yml) runs both
scripts on GitHub Actions and stores the results. The stored data reproduce the numbers of
Newton iterations and of degrees of freedom of Tables 5.1 and 5.2 of the article.

## Notes on the computations

**Quadrature of the source.** As in the article, the load $`\int_\Omega f\,v`$ is computed with the
default quadrature rule of NGSolve. In Case 2 the source $`f = |x|^{-0.97}`$ is singular at the
vertex $`(0, 0)`$, and this rule does not integrate it exactly on the elements at that corner. A
control run with a higher-order rule (`dx(bonus_intorder=8)`) gives estimators that are 12–22%
lower with uniform refinement and at most 0.4% lower on the pre-adapted meshes, and a different
sequence of adaptive meshes (25, 62, 111, 155, …, 164,512 degrees of freedom). With uniform
refinement and on the pre-adapted meshes, the errors change by less than 2% on the first mesh and
by less than 0.4% on the others. In all three cases the convergence rates of the error and of the
estimator on the finest meshes differ by at most 0.02 from those with the default rule.
Since the errors hardly change, the ratio of the estimator to the error is lower by the same
12–22% with uniform refinement, while on the pre-adapted meshes and on the last ten adaptive
meshes it stays between 1.07 and 1.12 with both rules. The stored results use the default rule.

**Limit of the direct attempts.** In all the stored runs the direct attempt converges on every
refined mesh, so the continuation is used only on the first mesh of each run. The direct attempts
need at most 24 Newton iterations, on the adaptive mesh with 189,902 degrees of freedom of Case 2,
so the limit of 30 of the article is not reached, and any limit of 24 or more gives the same
results. The FEniCSx version allows 50 iterations, because one of its direct attempts needs 32 (see
[`fem/fenicsx/scripts/article/README.md`](../../../fenicsx/scripts/article/README.md)).

**Initial guess on the refined meshes.** On each refined mesh, the direct attempt starts from the
solution on the previous mesh, that is, from $`u_h`$ and the residual representative $`r_h`$ copied to
the new mesh. The script [`direct_attempt_controls.py`](direct_attempt_controls.py) runs the
pre-adapted case with variants of the strategy, and its output is stored in
[`data/article/direct_attempt_controls.txt`](../../data/article/direct_attempt_controls.txt). In
this case, with $`p = 1.5`$, starting instead from the copied $`u_h`$ and $`r_h = 0`$ takes fewer
iterations: 9 on every refined mesh, against 15, 10, 10 and 9, and the error on the last mesh is
the same to ten digits. The FEniCSx version shows the same, with 9 iterations against 12, 22 and
32. This start is not the algorithm of the article, in which nested iteration interpolates the
whole solution, and it does not suit $`p > 2`$, where $`\kappa = 0`$ and the factor
$`|\nabla r_h|^{p-2}`$ of the Jacobian vanishes at $`r_h = 0`$ (notebook 02).

**Computation of the error.** The code takes the gradient of a grid function, so the error
$`\|u - u_h\|`$ is computed against the interpolant of $`u`$ in the continuous piecewise polynomials
of degree 8, with a quadrature rule of degree 10 (`minres_ngsolve.solver.compute_error`). Compared with
the same integral computed with the exact gradient of $`u`$, the relative difference is at most
$`8\cdot 10^{-4}`$, on the coarsest mesh of Case 2, where it decreases to $`8\cdot 10^{-5}`$ at 4,225
degrees of freedom, and below $`10^{-9}`$ in Case 1.

**Adaptive meshes.** Problem 2 is symmetric with respect to the diagonal $`x_1 = x_2`$, so Dörfler's
rule may have to choose between elements whose contributions differ only by rounding. On the first
mesh, for instance, the two mirror elements at the threshold differ by $`7\cdot 10^{-16}`$ in
relative terms. The meshes can therefore depend on the machine. On the machine of the workflow,
the stored mesh after 4 refinements differs from the one in Figure 5.3 in a few elements, while
the meshes after 0 and 8 refinements are the same. The numbers of degrees of freedom and of Newton
iterations, the errors and the estimators agree with those of the article on all 16 meshes.
