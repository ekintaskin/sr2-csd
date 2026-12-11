"""SR²-CSD: Spatially Regularized Super-Resolved Constrained Spherical Deconvolution."""

from .core.fit_qp import fit_qp
from .model import MRtrixCSDModel, SR2CSDModel
from .model_msmt import MultiShellCSDModel, MultiShellSR2CSDModel
from .utils.denoise import (
    calibrate_and_denoise_tv_chambolle_4d,
    calibrate_tv_chambolle_4d,
    denoise_tv_chambolle_K_4d,
)
from .utils.response import select_voxel
from .utils.sh_basis import convert_sh_descoteaux_tournier
from .utils.sh_projection import project_sh_coeffs_nonneg

__version__ = "0.1.0"

__all__ = (
    "calibrate_and_denoise_tv_chambolle_4d",
    "calibrate_tv_chambolle_4d",
    "convert_sh_descoteaux_tournier",
    "denoise_tv_chambolle_K_4d",
    "fit_qp",
    "MRtrixCSDModel",
    "MultiShellCSDModel",
    "MultiShellSR2CSDModel",
    "project_sh_coeffs_nonneg",
    "select_voxel",
    "SR2CSDModel",
)
