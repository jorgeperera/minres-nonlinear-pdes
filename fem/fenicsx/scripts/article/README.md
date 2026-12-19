# Reproducing the article with FEniCSx

These scripts recompute the numerical results of Section 5 of the revised version of the article
(I. Muga, J. Perera, S. Rojas and R. Ruiz-Baier, *A residual minimization approach for nonlinear
partial differential equations set in Banach spaces*, arXiv:2604.00341) with the module
`minres_fenicsx`. They are the same scripts as those of the NGSolve version in
[`fem/ngsolve/scripts/article`](../../../ngsolve/scripts/article), with the same parameters:
Formulation 1, the Euclidean norm of the gradient, the regularization $`\kappa = 10^{-30}`$ for
$`p < 2`$ and none for $`p \ge 2`$, Newton's tolerance $`10^{-10}`$ and the combined strategy, except
that the direct attempts may take up to 50 Newton iterations instead of the 30 of the article
(see *Case 2 with the pre-adapted mesh* below). The results of the article were computed with
NGSolve, so these scripts show what the same computations give with FEniCSx.

| Result | Script | Data | Output |
|---|---|---|---|
| Figure 5.1 and Table 5.1 (Case 1, smooth solutions in 2D and 3D) | [`case1_smooth.py`](case1_smooth.py) | [`data/article/case1_smooth.json`](../../data/article/case1_smooth.json) | `figures/article/MinRes_CR_unif_problem_1_*.pdf`, `figures/article/table1.txt` |
| Figures 5.2 and 5.3 and Table 5.2 (Case 2, singular source) | [`case2_singular.py`](case2_singular.py) | [`data/article/case2_singular.json`](../../data/article/case2_singular.json) | `figures/article/MinRes_CR_*_problem_2_*.pdf`, `figures/article/Mesh_CR_*.pdf`, `figures/article/table2.txt` |

Run them from `fem/fenicsx`:

```bash
python scripts/article/case1_smooth.py      # compute (about a minute), then plot
python scripts/article/case2_singular.py
python scripts/article/case2_singular.py --plot   # plot the stored data (recomputes only the meshes of Fig. 5.3)
```

The workflow [`.github/workflows/article.yml`](../../../../.github/workflows/article.yml) runs the
scripts of both versions on GitHub Actions and stores the results.

## Differences with the results of the article

The conclusions of the article hold with FEniCSx: in every run the rates of the error and of
the estimator agree with those of the NGSolve version to within 0.06, except the rate of the
estimator in 3D with $`p = 3`$ (1.10 against 1.04, on coarser meshes). The numbers differ for the
reasons explained in the appendix
[`A_library_comparison.ipynb`](../../notebooks/p_laplacian/A_library_comparison.ipynb) of the
tutorials.

**Case 1 in 2D.** The meshes are the same. The Newton iterations agree on every mesh except the
first, where FEniCSx needs one more (21 against 20 for $`p = 1.5`$, 44 against 43 for $`p = 3`$). The
errors differ by less than 0.7% and the estimators by less than 1.8%, with the largest
differences on the first mesh, because the boundary values and the quadrature of the load are
computed with the default settings of each library. In particular, the article defines
$`g_h`$ by the averages of the local $`L^2`$-projections of $`u`$ on the boundary edges, which is
what `Set` of NGSolve computes, whereas these scripts use `interpolate`, the default of
FEniCSx, which takes the values of $`u`$ at the boundary vertices.

**Case 1 in 3D.** The initial mesh is different. NGSolve meshes the unit cube with Netgen, and
FEniCSx starts from `create_unit_cube` with one cube divided into six tetrahedra. Both meshes are
refined once before the first solve, and the meshes of FEniCSx have about half as many degrees
of freedom (147, 989, 7,257 and 55,601, against 251, 1,821, 13,913 and 108,849). For $`p = 1.5`$
the Newton iterations are 21, 10, 12 and 13, against 23, 18, 18 and 17.

**Case 2 with uniform refinement.** The meshes are the same and both versions need 82 Newton
iterations in total. The errors differ by 1.8% on the first mesh and by less than 0.9% on the
others, but the estimators of FEniCSx are between 12% and 22% lower, because its default quadrature rule integrates the singular source with
degree 7, whereas NGSolve uses degree 2. The NGSolve version obtains estimators lower by the same
12–22% with a rule of higher order (see the notes in
[`fem/ngsolve/scripts/article/README.md`](../../../ngsolve/scripts/article/README.md)). The rates
are the same, 0.98 for the error and 0.70 for the estimator.

**Case 2 with the pre-adapted mesh.** The pre-adapted mesh has 444 elements, against 349 in
NGSolve (Section 8 of the appendix). Its uniform refinements have 939, 3,653, 14,409 and 57,233
degrees of freedom, and the next one would exceed the limit of 200,000, so FEniCSx computes four
meshes and NGSolve five. On the mesh with 57,233 degrees of freedom the direct attempt converges
in 32 Newton iterations. No other direct attempt of these scripts needs more than 22, and none of
the NGSolve version more than 24, so in both versions the continuation is used only on the first
mesh of each run. On the last mesh the rates of the error and of the estimator are 1.01 and 1.00, against
1.00 and 1.01.

This direct attempt is the reason for the limit of 50. With the limit of 30 of the article
(`combined_strategy(max_iterations_direct=30)` in [`common.py`](common.py)), it does not converge
within 30 iterations, and the combined strategy falls back on the continuation from $`p = 2`$:
that mesh then takes 70 Newton iterations in all instead of 32, and the run, including the
pre-adaptation, takes about twice as long (29 s against 14 s in a test on one machine). The
solution is the same: the error and the estimator differ by less than $`2\cdot 10^{-13}`$ in
relative terms. The other meshes and runs do not change, since their direct attempts need at
most 22 iterations. The limit of 50 thus changes only the Newton iterations on that mesh, by
avoiding the fallback.

On each refined mesh, the direct attempt starts from the solution on the previous mesh, that is,
from $`u_h`$ and the residual representative $`r_h`$ copied to the new mesh. The script
[`direct_attempt_controls.py`](direct_attempt_controls.py) runs this case with variants of the
strategy, all from the same pre-adapted mesh, and its output is stored in
[`data/article/direct_attempt_controls.txt`](../../data/article/direct_attempt_controls.txt). With
the quadrature of the load and the boundary values of NGSolve (`tests/conftest.py`), the refined
meshes need the same 12, 22 and 32 iterations, so these two choices are not the cause. Starting
instead from the copied $`u_h`$ and $`r_h = 0`$, every refined mesh needs 9 iterations, and the error
on the last mesh is the same to ten digits. The slow attempts therefore come from the copied
$`r_h`$ on the meshes that DOLFINx produces. On the meshes of the NGSolve version, which refines
the elements differently, the same copy needs at most 15 iterations.

*Observation.* In this case, with $`p = 1.5`$, the start from $`r_h = 0`$ takes fewer iterations in
both versions: 9 on every refined mesh, against 12, 22 and 32 here and 15, 10, 10 and 9 in NGSolve
(the same script in [`fem/ngsolve/scripts/article`](../../../ngsolve/scripts/article)). It is not
the algorithm of the article, in which nested iteration interpolates the whole solution, and it
does not suit $`p > 2`$, where $`\kappa = 0`$ and the factor $`|\nabla r_h|^{p-2}`$ of the Jacobian
vanishes at $`r_h = 0`$ (notebook 02).

**Case 2 with adaptive refinement.** DOLFINx refines the marked elements with the method of Plaza
and Carey, and NGSolve bisects them, so the adaptive meshes of Figure 5.3 differ. FEniCSx computes
15 meshes, up to 129,079 degrees of freedom, with 159 Newton iterations in total, against 16
meshes, up to 189,902, with 193 iterations. The rates of the error and of the estimator are 1.09
and 1.02, against 1.11 and 1.03.

**Computation of the error.** As in the NGSolve version, the error is computed against the
interpolant of $`u`$ in the continuous piecewise polynomials of degree 8, with a quadrature rule
of degree 10.
