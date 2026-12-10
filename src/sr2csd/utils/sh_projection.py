import numpy as np


def project_sh_coeffs_nonneg(sh_coeff, B_reg, *, threshold=0.0, pinv=None):
    """Clip FOD amplitudes from below and refit the SH coefficients.

    FODs are sampled with ``B_reg``, amplitudes below ``threshold`` are set to
    ``threshold``, and the result is mapped back to SH by least squares.

    Parameters
    ----------
    sh_coeff : ndarray (..., n_coeffs)
        SH coefficients.
    B_reg : ndarray (M, n_coeffs)
        SH basis sampled on a sphere.
    threshold : float, optional
        Lower bound for the amplitudes.
    pinv : ndarray (n_coeffs, M), optional
        Precomputed least-squares inverse of ``B_reg``.

    Returns
    -------
    ndarray (..., n_coeffs)
    """
    sh_coeff = np.asarray(sh_coeff)
    B_reg = np.asarray(B_reg)

    if pinv is None:
        BtB = B_reg.T @ B_reg
        pinv = np.linalg.solve(BtB, B_reg.T)

    fodf_amp = np.tensordot(sh_coeff, B_reg.T, axes=([sh_coeff.ndim - 1], [0]))
    fodf_amp = np.maximum(fodf_amp, threshold)
    thr_sh = np.tensordot(fodf_amp, pinv.T, axes=([fodf_amp.ndim - 1], [0]))

    return thr_sh
