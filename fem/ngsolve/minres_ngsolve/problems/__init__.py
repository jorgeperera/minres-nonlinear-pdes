"""Concrete problems."""

from .p_laplacian import (
    PLaplacian,
    liu_yan_singular,
    liu_yan_smooth,
    unit_cube_mesh,
    unit_square_mesh,
)

__all__ = ["PLaplacian", "liu_yan_singular", "liu_yan_smooth", "unit_cube_mesh", "unit_square_mesh"]
