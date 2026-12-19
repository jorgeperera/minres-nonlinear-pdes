# Reference results

For each problem, this folder holds the results that every implementation must reproduce: the number of degrees of freedom, the number of Newton iterations, the error and the error estimator on each mesh, together with the settings used to obtain them. Each implementation has regression tests that compare its results with these files.

## `p_laplacian/formulation1_reference.json`

The $`p`$-Laplacian with Formulation 1 (continuous $`\mathbb{P}_1`$ trial space, Crouzeix–Raviart test space) on the two test problems of the article:

- Problem 1: smooth radial solution centred outside the domain, at $`(-1,-1)`$;
- Problem 2: radial solution centred at the corner $`(0,0)`$, where the source is singular and the solution is not smooth.

The values were computed with the code used for the article, with NGSolve 6.2.2608. The numbers of Newton iterations count the Newton steps only: they were lowered on 29 November 2026, when the code used for the article stopped counting as an iteration the final check in which the residual is found to be below the tolerance (one less for every converged Newton solve); the other values did not change. The initial mesh is the unit square with `maxh = 1`, refined uniformly once; the Newton tolerance is $`10^{-10}`$ and the regularization parameter is $`10^{-12}`$.

The file has one entry per case. Each case gives the strategy (`continuation` or `combined`), the refinement (`uniform` or `adaptive_dorfler_0.5`), its options and a list of runs. Each run gives the problem, the value of $`p`$ and, for every mesh,

| Key | Meaning |
| --- | --- |
| `ndofs` | number of degrees of freedom of the mixed system |
| `newton_iterations` | Newton steps (linear systems solved with the Jacobian) on the mesh, including those of failed attempts |
| `error` | $`\lVert \nabla(u - u_h) \rVert_{L^p}`$ |
| `residual_norm` | $`\lVert \nabla r_h \rVert_{L^p}`$, the norm of the residual representative |
| `estimator` | $`\lVert \nabla r_h \rVert_{L^p}^{p-1}`$, the discrete dual norm of the residual |
| `converged` | whether the strategy converged (only present when it did not on some mesh) |

In the case `continuation_uniform_componentwise` the norm $`\lVert \nabla v \rVert_{L^p}`$ is replaced, in the test space and in the error, by $`\big(\sum_i \lVert \partial_i v \rVert_{L^p}^p\big)^{1/p}`$.

The cases cover continuation and the combined strategy with uniform and adaptive refinement, values of $`p`$ from 1.1 to 6, the exact Jacobian in Newton's method, the norm of the test space that sums over the components of the gradient, and settings that make the Newton homotopy, the fallback continuation and the reduction of the continuation step take place.
