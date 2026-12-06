# Finite element discretizations

The same algorithms are (or will be) implemented with two finite element libraries:

- [`ngsolve/`](ngsolve): [NGSolve](https://ngsolve.org). The code used for the article was written with NGSolve, and the reference results in [`../benchmarks/`](../benchmarks) come from it.
- [`fenicsx/`](fenicsx): [FEniCSx](https://fenicsproject.org) (`dolfinx`). The solver and tutorials 01 to 08 are available. Each version uses the default settings of its library, except where a default fails, and the appendix [`A_library_comparison.ipynb`](fenicsx/notebooks/p_laplacian/A_library_comparison.ipynb) explains where the results of both versions differ and why.

Both follow the same numbering of tutorials, and both are checked against the reference results in [`../benchmarks/`](../benchmarks). If you already use one of these libraries, start with that one; if you use neither, either one will do, since both contain the same tutorials.

Each library has its own environment, because both bring heavy dependencies that are better kept apart.
