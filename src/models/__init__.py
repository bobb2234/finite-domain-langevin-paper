"""Energy models and the numerical objects they are built from.

Implemented (Phase 4):

* :mod:`src.models.domain` -- bounded interval and uniform grid (spacing ``L/(N-1)``).
* :mod:`src.models.laplacian_basis` -- analytic Neumann/Dirichlet eigenfunctions,
  eigenvalues ``(m*pi/L)^2``, grid tabulation and the discrete inner product.
* :mod:`src.models.rbf_interpolation` -- normalized RBF weights and interpolation, exact
  autograd derivative, saturation-safe max-shift stabilization.
* :mod:`src.models.base` -- ``EnergyModel``: the single ``s = -grad E`` implementation.
* :mod:`src.models.spectral_energy` -- candidate S1 separable spectral energy.
* :mod:`src.models.rff_energy`, :mod:`src.models.mlp_energy` -- untuned baselines.

No model chooses a device or a dtype: both come from the caller (Phase 3 device policy).
"""

from src.models.base import EnergyModel
from src.models.domain import Grid
from src.models.laplacian_basis import LaplacianBasis
from src.models.mlp_energy import MLPEnergy
from src.models.rbf_interpolation import NormalizedRBFInterpolator
from src.models.rff_energy import RFFEnergy
from src.models.spectral_energy import SpectralEnergy, spectral_param_count

__all__ = [
    "EnergyModel",
    "Grid",
    "LaplacianBasis",
    "MLPEnergy",
    "NormalizedRBFInterpolator",
    "RFFEnergy",
    "SpectralEnergy",
    "spectral_param_count",
]
