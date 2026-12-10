import warnings

import numpy as np
import scipy.linalg as la
import scipy.linalg.lapack as ll

potrf, potrs = ll.get_lapack_funcs(('potrf', 'potrs'))


def _solve_cholesky(Q, z):
    L, info = potrf(Q, lower=False, overwrite_a=False, clean=False)
    if info > 0:
        msg = "%d-th leading minor not positive definite" % info
        raise la.LinAlgError(msg)
    if info < 0:
        msg = 'illegal value in %d-th argument of internal potrf' % -info
        raise ValueError(msg)
    f, info = potrs(L, z, lower=False, overwrite_b=False)
    if info != 0:
        msg = 'illegal value in %d-th argument of internal potrs' % -info
        raise ValueError(msg)
    return f


def csdeconv_mrtrix(dwsignal, X, B_reg, tau=0.1, convergence=50, eta=1, P=None):
    r"""Super-resolved CSD for one voxel, with MRtrix3's solver settings.

    Adapted from ``dipy.reconst.csdeconv.csdeconv`` [1]_ with the defaults of
    MRtrix3's ``dwi2fod csd``: amplitudes below 0 (not ``tau`` times the mean)
    are penalized, the penalty is weighted by ``eta``, and a ridge term
    ``0.0002 * Q[0, 0]`` keeps each system positive definite.

    Parameters
    ----------
    dwsignal : ndarray (N,)
        Diffusion-weighted signal to deconvolve.
    X : ndarray (N, n_coeffs)
        Forward matrix from FOD SH coefficients to DW signal.
    B_reg : ndarray (M, n_coeffs)
        SH basis sampled on the constraint sphere (scaled by lambda).
    tau : float, optional
        Kept for API compatibility with DIPY's ``csdeconv``; it has no effect
        (the negativity threshold is 0).
    convergence : int, optional
        Maximum number of iterations.
    eta : float, optional
        Weight of the negativity penalty.
    P : ndarray, optional
        Precomputed ``X.T @ X``.

    Returns
    -------
    fodf_sh : ndarray (n_coeffs,)
        FOD SH coefficients.
    num_it : int
        Number of iterations used.

    References
    ----------
    .. [1] Tournier, J.D., et al. NeuroImage 2007. Robust determination of the
           fibre orientation distribution in diffusion MRI: Non-negativity
           constrained super-resolved spherical deconvolution.
    """
    if P is None:
        P = np.dot(X.T, X)
    z = np.dot(X.T, dwsignal)

    Pt = P + 0.0002 * P[0,0] * np.eye(P.shape[0])
    fodf_sh = _solve_cholesky(Pt, z)

    # For the first iteration we use a smooth FOD that only uses SH orders up
    # to 4 (the first 15 coefficients).
    fodf = np.dot(B_reg[:, :15], fodf_sh[:15])
    threshold = 0  # MRtrix3; DIPY uses B_reg[0, 0] * fodf_sh[0] * tau
    where_fodf_small = (fodf < threshold).nonzero()[0]

    # If the low-order fodf does not have any values less than threshold, the
    # full-order fodf is used.
    if len(where_fodf_small) == 0:
        fodf = np.dot(B_reg, fodf_sh)
        where_fodf_small = (fodf < threshold).nonzero()[0]
        # If the fodf still has no values less than threshold, return the fodf.
        if len(where_fodf_small) == 0:
            return fodf_sh, 0

    for num_it in range(1, convergence + 1):
        # This is the super-resolved trick.  Wherever there is a negative
        # amplitude value on the fODF, it concatenates a value to the S vector
        # so that the estimation can focus on trying to eliminate it. In a
        # sense, this "adds" a measurement, which can help to better estimate
        # the fodf_sh, even if you have more SH coefficients to estimate than
        # actual S measurements.

        H = B_reg.take(where_fodf_small, axis=0)

        # We use the Cholesky decomposition to solve for the SH coefficients.
        # MRtrix3 settings: weight eta on the penalty, plus a small ridge term.
        Q = P + eta * np.dot(H.T, H)
        Q = Q + np.eye(Q.shape[0]) * 0.0002 * Q[0,0]
        fodf_sh = _solve_cholesky(Q, z)

        # Sample the FOD using the regularization sphere and compute k.
        fodf = np.dot(B_reg, fodf_sh)
        where_fodf_small_last = where_fodf_small
        where_fodf_small = (fodf < threshold).nonzero()[0]

        if (len(where_fodf_small) == len(where_fodf_small_last) and
                (where_fodf_small == where_fodf_small_last).all()):
            break
    else:
        msg = 'maximum number of iterations exceeded - failed to converge'
        warnings.warn(msg)

    return fodf_sh, num_it
