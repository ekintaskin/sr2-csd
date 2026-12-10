import numpy as np

from .qp_solver import csdeconv_qp


def fit_qp(dwi_data, voxel_sh, rho, X, B_reg, tau=0.1):
    """SR²-CSD QP step for one voxel.

    Parameters
    ----------
    dwi_data : ndarray (N,)
        Diffusion-weighted signal (b=0 volumes removed).
    voxel_sh : ndarray (n_coeffs,)
        Prior SH coefficients for this voxel.
    rho : float
        Weight of the prior (scaled internally by ``max(X)``).
    X : ndarray (N, n_coeffs)
        Forward matrix from FOD SH coefficients to DW signal.
    B_reg : ndarray (M, n_coeffs)
        SH basis sampled on the constraint sphere.
    tau : float, optional
        Kept for API compatibility; it has no effect.

    Returns
    -------
    ndarray (n_coeffs,)
        FOD SH coefficients (zeros if the signal is all zero).
    """
    if np.sum(dwi_data) == 0:
        return np.zeros_like(voxel_sh)
    return csdeconv_qp(dwi_data, voxel_sh, rho, X, B_reg)
