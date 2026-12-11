import inspect
from pathlib import Path

import numpy as np
from dipy.reconst.csdeconv import ConstrainedSphericalDeconvModel
from dipy.reconst.shm import SphHarmFit

from .core.csdeconv_mrtrix import csdeconv_mrtrix
from .core.fit_qp import fit_qp
from .utils.denoise import calibrate_and_denoise_tv_chambolle_4d
from .utils.multi_voxel import multi_voxel_fit_qp
from .utils.sh_projection import project_sh_coeffs_nonneg

# DIPY 1.9 renamed ``sh_order`` to ``sh_order_max`` (the old name stops working
# in DIPY 2.0). Pass whichever name the installed DIPY expects.
_SH_ORDER_ARG = (
    "sh_order_max"
    if "sh_order_max" in inspect.signature(ConstrainedSphericalDeconvModel.__init__).parameters
    else "sh_order"
)


class _PriorPipelineMixin:
    """Settings and denoising step shared by the SR²-CSD models."""

    def _init_prior_pipeline(
        self,
        *,
        rho,
        use_prior_pipeline,
        denoise,
        denoise_k_range,
        denoise_eps,
        denoise_max_num_iter,
        denoise_verbose,
        denoise_mask,
        denoise_mask_volumes,
        csd_use_mask,
        projection_threshold,
    ):
        self.rho = float(rho)
        self.use_prior_pipeline = bool(use_prior_pipeline)
        self.denoise = bool(denoise)
        if denoise_k_range is None:
            denoise_k_range = np.arange(0.25, 5, 0.1)
        self.denoise_k_range = np.asarray(denoise_k_range)
        self.denoise_eps = float(denoise_eps)
        self.denoise_max_num_iter = int(denoise_max_num_iter)
        self.denoise_verbose = bool(denoise_verbose)
        self.denoise_mask = denoise_mask
        self.denoise_mask_volumes = bool(denoise_mask_volumes)
        self.csd_use_mask = bool(csd_use_mask)
        self.projection_threshold = float(projection_threshold)
        self._prior_sh = None

    def _denoise_sh(self, sh_coeff, mask):
        """J-invariant calibration + TV denoising of SH coefficient volumes."""
        if not self.denoise:
            return sh_coeff
        denoise_mask = self.denoise_mask if self.denoise_mask is not None else mask
        if isinstance(denoise_mask, (str, Path)):
            from dipy.io.image import load_nifti

            denoise_mask, _ = load_nifti(str(denoise_mask))
        if denoise_mask is not None and np.ndim(denoise_mask) != 3:
            raise ValueError("denoise_mask must be a 3D array or a path to a 3D NIfTI mask.")
        denoised, _, _, _ = calibrate_and_denoise_tv_chambolle_4d(
            sh_coeff,
            K_range=self.denoise_k_range,
            mask=denoise_mask,
            mask_volumes=self.denoise_mask_volumes,
            eps=self.denoise_eps,
            max_num_iter=self.denoise_max_num_iter,
            verbose=self.denoise_verbose,
        )
        return denoised

    def _check_prior_shape(self, data, prior_sh):
        prior_sh = np.asarray(prior_sh)
        expected = data.shape[:-1] + (self._X.shape[1],)
        if prior_sh.shape != expected:
            raise ValueError(
                f"prior_sh must have shape {expected}, got {prior_sh.shape}"
            )
        return prior_sh


class MRtrixCSDModel(ConstrainedSphericalDeconvModel):
    """Super-resolved CSD using MRtrix3's solver settings.

    Same model as DIPY's ``ConstrainedSphericalDeconvModel``, but each voxel is
    fitted with :func:`~sr2csd.core.csdeconv_mrtrix.csdeconv_mrtrix`
    (negativity threshold 0, weight ``eta`` on the negativity penalty and a
    small ridge term, as in MRtrix3).

    Parameters
    ----------
    gtab : GradientTable
    response : tuple or AxSymShResponse
        Single-fiber response, as for DIPY's CSD model.
    sh_order : int
        Maximal (even) spherical harmonics order.
    tau : float, optional
        Kept for API compatibility with DIPY's CSD model. It has no effect:
        the negativity threshold is fixed at 0, as in MRtrix3.
    convergence : int, optional
        Maximum number of iterations of the super-resolved CSD solver.
    eta : float, optional
        Weight of the non-negativity penalty.
    **kwargs
        Passed on to ``ConstrainedSphericalDeconvModel`` (e.g. ``reg_sphere``).
    """

    def __init__(self, gtab, response, sh_order, *, tau=0.1, convergence=50, eta=1.0, **kwargs):
        super().__init__(
            gtab,
            response,
            **{_SH_ORDER_ARG: sh_order},
            tau=tau,
            convergence=convergence,
            **kwargs,
        )
        self.tau = float(tau)
        self.convergence = int(convergence)
        self.eta = float(eta)

    @multi_voxel_fit_qp
    def _fit_csd(self, data, idx=None, verbose=False):
        """Fit a single voxel (wrapped to handle volumes)."""
        dwi_data = data[self._where_dwi]

        if np.sum(dwi_data) == 0:
            return SphHarmFit(self, np.zeros(self._X.shape[1]), None)

        voxel_sh, _ = csdeconv_mrtrix(
            dwi_data,
            self._X,
            self.B_reg,
            self.tau,
            convergence=self.convergence,
            eta=self.eta,
            P=self._P,
        )
        return SphHarmFit(self, voxel_sh, None)

    def fit(self, data, mask=None, verbose=False, n_jobs=1):
        """Fit the model to a single voxel (1D) or a volume (4D).

        Parameters
        ----------
        data : ndarray
            Diffusion signal, shape ``(N,)`` or ``(X, Y, Z, N)``.
        mask : ndarray, optional
            Boolean 3D mask; voxels outside it are not fitted.
        verbose : bool, optional
            Show a progress bar (requires ``tqdm``).
        n_jobs : int, optional
            Number of processes for the voxel-wise fits (``-1``: one per
            CPU). The results do not depend on it.
        """
        return self._fit_csd(data, mask=mask, verbose=verbose, n_jobs=n_jobs)


class SR2CSDModel(_PriorPipelineMixin, ConstrainedSphericalDeconvModel):
    """SR²-CSD: spatially regularized super-resolved CSD.

    ``fit`` runs the full method:

    1. super-resolved CSD (:class:`MRtrixCSDModel`) to get an initial FOD field;
    2. TV-Chambolle denoising of the SH coefficient volumes, with the strength
       calibrated by self-supervised J-invariant denoising;
    3. projection of the denoised FODs onto non-negative amplitudes;
    4. a quadratic program per voxel that fits the data while staying close
       (weight ``rho``) to that spatial prior, under non-negativity constraints.

    Parameters
    ----------
    gtab : GradientTable
    response : tuple or AxSymShResponse
        Single-fiber response, as for DIPY's CSD model.
    sh_order : int
        Maximal (even) spherical harmonics order.
    rho : float
        Weight of the spatial prior in the QP step (scaled internally by
        ``max(X)``).
    tau : float, optional
        Kept for API compatibility with DIPY's CSD model. It has no effect
        (see :class:`MRtrixCSDModel`).
    convergence : int, optional
        Maximum number of iterations of the CSD prior solver.
    eta : float, optional
        Weight of the non-negativity penalty in the CSD prior.
    use_prior_pipeline : bool, optional
        If False, ``fit`` skips steps 2-3 and uses the plain CSD estimate of
        each voxel as its prior.
    denoise : bool, optional
        If False, skip step 2 (the CSD prior is projected without denoising).
    denoise_k_range : array-like, optional
        Candidate TV weights, as multiples of the estimated noise level.
        Default ``np.arange(0.25, 5, 0.1)``.
    denoise_eps, denoise_max_num_iter : optional
        Stopping criteria of ``skimage.restoration.denoise_tv_chambolle``.
    denoise_verbose : bool, optional
        Print timing and the selected K.
    denoise_mask : ndarray or path, optional
        3D mask (array or NIfTI path) used for noise estimation and denoising.
        Defaults to the ``mask`` passed to ``fit``.
    denoise_mask_volumes : bool, optional
        If True (default), each SH coefficient volume is multiplied by the
        denoising mask before TV denoising (zero outside it). If False, the
        mask is only used to estimate the noise level.
    csd_use_mask : bool, optional
        Whether the CSD prior is fitted only inside the ``mask`` passed to
        ``fit``.
    projection_threshold : float, optional
        Lower bound applied to FOD amplitudes in step 3.
    **kwargs
        Passed on to ``ConstrainedSphericalDeconvModel`` (e.g. ``reg_sphere``).
    """

    def __init__(
        self,
        gtab,
        response,
        sh_order,
        *,
        rho,
        tau=0.1,
        convergence=50,
        eta=1.0,
        use_prior_pipeline=True,
        denoise=True,
        denoise_k_range=None,
        denoise_eps=2e-4,
        denoise_max_num_iter=200,
        denoise_verbose=False,
        denoise_mask=None,
        denoise_mask_volumes=True,
        csd_use_mask=True,
        projection_threshold=0.0,
        **kwargs,
    ):
        super().__init__(
            gtab,
            response,
            **{_SH_ORDER_ARG: sh_order},
            tau=tau,
            convergence=convergence,
            **kwargs,
        )
        self.gtab = gtab
        self.response = response
        self.sh_order = sh_order
        self.tau = float(tau)
        self.convergence = int(convergence)
        self.eta = float(eta)
        self._init_prior_pipeline(
            rho=rho,
            use_prior_pipeline=use_prior_pipeline,
            denoise=denoise,
            denoise_k_range=denoise_k_range,
            denoise_eps=denoise_eps,
            denoise_max_num_iter=denoise_max_num_iter,
            denoise_verbose=denoise_verbose,
            denoise_mask=denoise_mask,
            denoise_mask_volumes=denoise_mask_volumes,
            csd_use_mask=csd_use_mask,
            projection_threshold=projection_threshold,
        )

    @multi_voxel_fit_qp
    def _fit_qp(self, data, idx=None, verbose=False):
        """QP step for a single voxel (wrapped to handle volumes).

        Uses the voxel's entry of ``self._prior_sh`` as prior if set, and the
        voxel's own CSD estimate otherwise.
        """
        dwi_data = data[self._where_dwi]

        if np.sum(dwi_data) == 0:
            return SphHarmFit(self, np.zeros(self._X.shape[1]), None)

        if self._prior_sh is not None:
            voxel_sh = self._prior_sh if idx is None else self._prior_sh[idx]
        else:
            voxel_sh, _ = csdeconv_mrtrix(
                dwi_data,
                self._X,
                self.B_reg,
                self.tau,
                convergence=self.convergence,
                eta=self.eta,
                P=self._P,
            )

        shm_coeff = fit_qp(
            dwi_data,
            voxel_sh,
            rho=self.rho,
            X=self._X,
            B_reg=self.B_reg,
            tau=self.tau,
        )
        return SphHarmFit(self, shm_coeff, None)

    def fit_with_prior(self, data, prior_sh, mask=None, verbose=False, n_jobs=1):
        """Run only the QP step, with a precomputed SH prior.

        Parameters
        ----------
        data : ndarray
            Diffusion signal, shape ``(N,)`` or ``(X, Y, Z, N)``.
        prior_sh : ndarray
            Prior SH coefficients, shape ``data.shape[:-1] + (n_coeffs,)``.
        mask : ndarray, optional
            Boolean 3D mask; voxels outside it are not fitted.
        verbose : bool, optional
            Show a progress bar (requires ``tqdm``).
        n_jobs : int, optional
            Number of processes for the voxel-wise fits (``-1``: one per
            CPU). The results do not depend on it.
        """
        self._prior_sh = self._check_prior_shape(data, prior_sh)
        try:
            return self._fit_qp(data, mask=mask, verbose=verbose, n_jobs=n_jobs)
        finally:
            self._prior_sh = None

    def fit(self, data, mask=None, verbose=False, n_jobs=1):
        """Fit SR²-CSD to a volume (see the class docstring for the steps).

        Parameters
        ----------
        data : ndarray
            Diffusion signal, shape ``(X, Y, Z, N)`` (or ``(N,)`` when
            ``use_prior_pipeline=False``).
        mask : ndarray, optional
            3D mask. It limits the CSD prior (if ``csd_use_mask``) and is the
            default ``denoise_mask``. The final QP step is run on every
            non-zero voxel, as in the original implementation.
        verbose : bool, optional
            Show progress bars (requires ``tqdm``).
        n_jobs : int, optional
            Number of processes for the voxel-wise fits (``-1``: one per
            CPU). The results do not depend on it.
        """
        if not self.use_prior_pipeline:
            return self._fit_qp(data, mask=mask, verbose=verbose, n_jobs=n_jobs)

        # (1) CSD prior
        csd_model = MRtrixCSDModel(
            self.gtab,
            self.response,
            sh_order=self.sh_order,
            tau=self.tau,
            convergence=self.convergence,
            eta=self.eta,
        )
        csd_mask = mask if self.csd_use_mask else None
        sh_coeff = csd_model.fit(data, mask=csd_mask, verbose=verbose, n_jobs=n_jobs).shm_coeff

        # (2) J-invariant calibration + TV denoising
        sh_coeff = self._denoise_sh(sh_coeff, mask)

        # (3) Non-negative projection
        prior_sh = project_sh_coeffs_nonneg(
            sh_coeff,
            csd_model.B_reg,
            threshold=self.projection_threshold,
        )

        # (4) QP with the spatial prior
        return self.fit_with_prior(data, prior_sh, mask=None, verbose=verbose, n_jobs=n_jobs)
