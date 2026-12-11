"""Multi-shell multi-tissue (MSMT) models: MSMT-CSD and SR²-CSD."""

import inspect

import numpy as np
from dipy.core.geometry import cart2sphere
from dipy.reconst.mcsd import MSDeconvFit, MultiShellDeconvModel
from dipy.reconst.shm import real_sh_descoteaux

from .core.fit_qp import fit_qp
from .core.qp_solver import msmt_csd_qp
from .model import _PriorPipelineMixin
from .utils.multi_voxel import multi_voxel_fit_qp
from .utils.sh_projection import project_sh_coeffs_nonneg

# DIPY 1.9 renamed ``sh_order`` to ``sh_order_max`` (the old name stops working
# in DIPY 2.0). Pass whichever name the installed DIPY expects.
_SH_ORDER_ARG = (
    "sh_order_max"
    if "sh_order_max" in inspect.signature(MultiShellDeconvModel.__init__).parameters
    else "sh_order"
)


class MultiShellCSDModel(MultiShellDeconvModel):
    """Multi-shell multi-tissue CSD (MSMT-CSD), solved with quadprog.

    Same model as DIPY's ``MultiShellDeconvModel`` (Jeurissen et al. 2014):
    isotropic GM and CSF compartments plus a WM FOD, fitted to all shells
    under non-negativity constraints. Each voxel is solved with
    :func:`~sr2csd.core.qp_solver.msmt_csd_qp` (quadprog), as in the original
    SR²-CSD implementation, so CVXPY is not needed.

    Parameters
    ----------
    gtab : GradientTable
    response : MultiShellResponse or ndarray
        Multi-shell, multi-tissue response, e.g. from
        ``dipy.reconst.mcsd.multi_shell_fiber_response``.
    sh_order : int, optional
        Maximal (even) SH order of the WM FOD.
    reg_sphere : Sphere, optional
        Sphere on which non-negativity is enforced. Default: DIPY's
        ``default_sphere``.
    iso : int, optional
        Number of isotropic compartments.

    Attributes
    ----------
    B_reg : ndarray
        Constraint matrix: identity on the isotropic compartments, SH basis
        sampled on ``reg_sphere`` for the WM FOD.
    """

    def __init__(self, gtab, response, sh_order=8, *, reg_sphere=None, iso=2):
        kwargs = {_SH_ORDER_ARG: sh_order, "iso": iso}
        if reg_sphere is not None:
            kwargs["reg_sphere"] = reg_sphere
        super().__init__(gtab, response, **kwargs)
        self.sh_order = sh_order

        # Same constraint matrix as DIPY builds internally for its fitter.
        _, theta, phi = cart2sphere(*self.sphere.vertices.T)
        odf_reg = real_sh_descoteaux(sh_order, theta, phi)[0]
        n_iso = self.response.iso
        B_reg = np.zeros((n_iso + odf_reg.shape[0], n_iso + odf_reg.shape[1]))
        B_reg[:n_iso, :n_iso] = np.eye(n_iso)
        B_reg[n_iso:, n_iso:] = odf_reg
        self.B_reg = B_reg
        self._P = self._X.T @ self._X

    @property
    def n_iso(self):
        """Number of isotropic compartments (coefficients before the WM FOD)."""
        return self.response.iso

    @multi_voxel_fit_qp
    def _fit_csd(self, data, idx=None, verbose=False):
        """Fit a single voxel (wrapped to handle volumes)."""
        if np.sum(data) == 0:
            return MSDeconvFit(self, np.zeros(self._X.shape[1]), None)
        coeff = msmt_csd_qp(data, self._X, self.B_reg, P=self._P)
        return MSDeconvFit(self, coeff, None)

    def fit(self, data, mask=None, verbose=False, n_jobs=1):
        """Fit the model to a single voxel (1D) or a volume (4D).

        Parameters
        ----------
        data : ndarray
            Diffusion signal (all volumes), shape ``(N,)`` or ``(X, Y, Z, N)``.
        mask : ndarray, optional
            Boolean 3D mask; voxels outside it are not fitted.
        verbose : bool, optional
            Show a progress bar (requires ``tqdm``).
        n_jobs : int, optional
            Number of processes for the voxel-wise fits (``-1``: one per
            CPU). The results do not depend on it.

        Returns
        -------
        fit
            ``fit.shm_coeff`` is the WM FOD (SH), ``fit.all_shm_coeff`` all
            coefficients (CSF, GM, then WM) and ``fit.volume_fractions`` the
            tissue fractions.
        """
        return self._fit_csd(data, mask=mask, verbose=verbose, n_jobs=n_jobs)


class MultiShellSR2CSDModel(_PriorPipelineMixin, MultiShellCSDModel):
    """SR²-CSD for multi-shell data, with multi-tissue (WM, GM, CSF) modelling.

    ``fit`` runs the full method:

    1. MSMT-CSD (:class:`MultiShellCSDModel`) to get initial tissue
       coefficients and WM FODs;
    2. TV-Chambolle denoising of the WM FOD SH volumes, with the strength
       calibrated by self-supervised J-invariant denoising;
    3. projection of the denoised WM FODs onto non-negative amplitudes;
    4. a quadratic program per voxel over all tissues that fits the data while
       staying close (weight ``rho``) to the prior: the GM and CSF values from
       step 1 and the WM FOD from step 3.

    Parameters
    ----------
    gtab : GradientTable
    response : MultiShellResponse or ndarray
        Multi-shell, multi-tissue response.
    sh_order : int
        Maximal (even) SH order of the WM FOD.
    rho : float
        Weight of the prior in the QP step (scaled internally by ``max(X)``).
    reg_sphere, iso : optional
        As in :class:`MultiShellCSDModel`.
    use_prior_pipeline : bool, optional
        If False, ``fit`` skips steps 2-3 and uses each voxel's own MSMT-CSD
        estimate as its prior.
    denoise, denoise_k_range, denoise_eps, denoise_max_num_iter,
    denoise_verbose, denoise_mask, denoise_mask_volumes, csd_use_mask,
    projection_threshold : optional
        As in :class:`~sr2csd.SR2CSDModel`; they apply to the WM FOD.
    """

    def __init__(
        self,
        gtab,
        response,
        sh_order,
        *,
        rho,
        reg_sphere=None,
        iso=2,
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
    ):
        super().__init__(gtab, response, sh_order, reg_sphere=reg_sphere, iso=iso)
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
        voxel's own MSMT-CSD estimate otherwise.
        """
        if np.sum(data) == 0:
            return MSDeconvFit(self, np.zeros(self._X.shape[1]), None)

        if self._prior_sh is not None:
            prior = self._prior_sh if idx is None else self._prior_sh[idx]
        else:
            prior = msmt_csd_qp(data, self._X, self.B_reg, P=self._P)

        coeff = fit_qp(data, prior, rho=self.rho, X=self._X, B_reg=self.B_reg)
        return MSDeconvFit(self, coeff, None)

    def fit_with_prior(self, data, prior_sh, mask=None, verbose=False, n_jobs=1):
        """Run only the QP step, with a precomputed prior.

        Parameters
        ----------
        data : ndarray
            Diffusion signal (all volumes), shape ``(N,)`` or ``(X, Y, Z, N)``.
        prior_sh : ndarray
            Prior coefficients for all tissues (CSF, GM, then WM SH), shape
            ``data.shape[:-1] + (n_iso + n_wm_coeffs,)``.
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
            Diffusion signal (all volumes), shape ``(X, Y, Z, N)`` (or
            ``(N,)`` when ``use_prior_pipeline=False``).
        mask : ndarray, optional
            3D mask. It limits the MSMT-CSD prior (if ``csd_use_mask``) and is
            the default ``denoise_mask``. The final QP step is run on every
            non-zero voxel, as in the original implementation.
        verbose : bool, optional
            Show progress bars (requires ``tqdm``).
        n_jobs : int, optional
            Number of processes for the voxel-wise fits (``-1``: one per
            CPU). The results do not depend on it.

        Returns
        -------
        fit
            ``fit.shm_coeff`` is the WM FOD (SH), ``fit.all_shm_coeff`` all
            coefficients (CSF, GM, then WM) and ``fit.volume_fractions`` the
            tissue fractions.
        """
        if not self.use_prior_pipeline:
            return self._fit_qp(data, mask=mask, verbose=verbose, n_jobs=n_jobs)

        # (1) MSMT-CSD prior
        csd_mask = mask if self.csd_use_mask else None
        all_sh = self._fit_csd(data, mask=csd_mask, verbose=verbose, n_jobs=n_jobs).all_shm_coeff
        iso_sh, wm_sh = all_sh[..., : self.n_iso], all_sh[..., self.n_iso :]

        # (2) J-invariant calibration + TV denoising of the WM FOD
        wm_sh = self._denoise_sh(wm_sh, mask)

        # (3) Non-negative projection of the WM FOD
        wm_sh = project_sh_coeffs_nonneg(
            wm_sh,
            self.B_reg[self.n_iso :, self.n_iso :],
            threshold=self.projection_threshold,
        )

        # (4) QP over all tissues, with the GM/CSF values from (1) as their prior
        prior_sh = np.concatenate([iso_sh, wm_sh], axis=-1)
        return self.fit_with_prior(data, prior_sh, mask=None, verbose=verbose, n_jobs=n_jobs)
