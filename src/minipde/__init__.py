"""MiniPDE: difusion estacionaria 1D con conductividad variable."""

from .mesh import Mesh1D
from .boundary_conditions import Dirichlet, Robin
from .models.diffusion_stationary import DiffusionProblem, Solution

__all__ = ["Mesh1D", "Dirichlet", "Robin", "DiffusionProblem", "Solution"]
__version__ = "0.1.0"
