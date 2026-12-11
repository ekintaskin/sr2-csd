import numpy as np
from qpsolvers import solve_qp


def csdeconv_qp(dwsignal, voxel_sh, rho, X, B_reg):
    r"""Spatially regularized CSD for one voxel, solved as a QP (quadprog).

    Solves

    .. math::

        \min_f \; \tfrac12 \|X f - s\|^2 + \tfrac12 \tilde\rho^2 \|f - f_{prior}\|^2
        \quad \text{s.t.} \quad B_{reg} f \ge 0,

    with :math:`\tilde\rho = \rho \max(X)`.

    Parameters
    ----------
    dwsignal : ndarray (N,)
        Diffusion-weighted signal.
    voxel_sh : ndarray (n_coeffs,)
        Prior SH coefficients :math:`f_{prior}`.
    rho : float
        Weight of the prior.
    X : ndarray (N, n_coeffs)
        Forward matrix from FOD SH coefficients to DW signal.
    B_reg : ndarray (M, n_coeffs)
        SH basis sampled on the constraint sphere.

    Returns
    -------
    ndarray (n_coeffs,)
        FOD SH coefficients.
    """
    scaled_rho = rho * np.amax(X)
    P = X.T @ X + scaled_rho**2 * np.identity(X.shape[1])
    q = -(X.T @ dwsignal + scaled_rho**2 * voxel_sh)
    G = -np.asarray(B_reg)
    h = np.zeros(G.shape[0])
    return solve_qp(P=P, q=q, G=G, h=h, solver="quadprog")
