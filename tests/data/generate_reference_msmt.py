"""Generate ``sherbrooke_msmt_reference.npz``: reference values for the
multi-shell, multi-tissue regression tests.

The values come from the original research implementation of SR²-CSD (a DIPY
fork, branch ``regularized_super_csd``), *not* from this package. It runs the
multi-shell pipeline of the research code (MSMT.py) on a crop of DIPY's
Sherbrooke 3-shell dataset and stores, for a few voxels and a small block, the
inputs and outputs of each stage. Regenerate only if the reference changes:

    PYTHONPATH=/path/to/research/dipy python tests/data/generate_reference_msmt.py

Settings: response thresholds of MSMT.py, ``sh_order=8``, ``rho=1``, K grid
``np.arange(0.25, 5, 0.1)``. The WM FOD volumes are denoised with the mask
applied to them (as in sr2csd.py); the block test also stores the variant
where the mask is only used to estimate the noise (as in MSMT.py).
"""

from pathlib import Path

import numpy as np
from dipy.core.gradients import gradient_table, unique_bvals_tolerance
from dipy.data import get_fnames
from dipy.denoise.localpca import mppca
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti
from dipy.reconst.mcsd import (
    MultiShellDeconvModel,
    mask_for_response_msmt,
    multi_shell_fiber_response,
    response_from_mask_msmt,
)
from dipy.segment.mask import median_otsu
from skimage.restoration import calibrate_denoiser, denoise_tv_chambolle, estimate_sigma

import dipy.reconst.mcsd as _mcsd

if not hasattr(_mcsd, "QpFitter_qp"):
    raise RuntimeError("Run with PYTHONPATH pointing at the SR²-CSD research DIPY fork.")

HERE = Path(__file__).resolve().parent
LMAX = 8
K_GRID = np.arange(0.25, 5, 0.1)
CROP = (slice(40, 72), slice(40, 72), slice(24, 40))  # 32 x 32 x 16 voxels
N_VOXELS = 60
BLOCK = (slice(8, 24), slice(8, 24), slice(0, 16))   # inside the crop
BLOCK_COEFFS = 4


def make_denoiser(mask, mask_volumes):
    """Research TV-Chambolle denoiser (mask was hard-coded in the original)."""

    def denoise(data_4d, K):
        out = np.zeros(np.shape(data_4d))
        for v in range(data_4d.shape[3]):
            vol = data_4d[:, :, :, v]
            if mask_volumes:
                vol = vol * mask
            sigma = np.mean(estimate_sigma(vol[mask != 0], channel_axis=None))
            out[:, :, :, v] = denoise_tv_chambolle(
                vol, weight=K * sigma, eps=0.0002, max_num_iter=200, channel_axis=None)
        return out

    return denoise


def calibrate_and_denoise(sh, mask, mask_volumes):
    denoise = make_denoiser(mask, mask_volumes)
    _, (params, losses) = calibrate_denoiser(
        sh, denoise, denoise_parameters={"K": K_GRID}, extra_output=True)
    best_K = params[int(np.argmin(losses))]["K"]
    return denoise(sh, best_K), best_K, np.asarray(losses)


def main():
    fraw, fbval, fbvec = get_fnames("sherbrooke_3shell")
    raw, _ = load_nifti(fraw)
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    bvecs[:, 0] *= -1
    gtab = gradient_table(bvals, bvecs)

    # Responses from the full volume, with MSMT.py's thresholds.
    mask_wm, mask_gm, mask_csf = mask_for_response_msmt(
        gtab, raw, roi_radii=10, wm_fa_thr=0.7, gm_fa_thr=0.3, csf_fa_thr=0.15,
        gm_md_thr=0.001, csf_md_thr=0.0032)
    rwm, rgm, rcsf = response_from_mask_msmt(gtab, raw, mask_wm, mask_gm, mask_csf)
    response = multi_shell_fiber_response(
        sh_order=LMAX, bvals=unique_bvals_tolerance(gtab.bvals),
        wm_rf=rwm, gm_rf=rgm, csf_rf=rcsf)

    # Brain mask as in the Sherbrooke scripts, then crop and denoise (MP-PCA).
    _, brain = median_otsu(raw[..., np.where(bvals == 0)], median_radius=2, numpass=1)
    mask = brain[:, :, :, 0, 0][CROP]
    data = mppca(raw[CROP].astype(float), patch_radius=2)

    model = MultiShellDeconvModel(gtab, response, sh_order=LMAX)
    all_sh = model.fit(data).all_shm_coeff
    wm = all_sh[..., 2:]

    den, best_K, losses = calibrate_and_denoise(wm, mask, mask_volumes=True)

    B = model.B_reg[2:, 2:]
    amp = np.einsum("ij,xyzj->xyzi", B, den)
    amp[amp < 0] = 0
    thr = np.einsum("ij,xyzj->xyzi", np.linalg.inv(B.T @ B) @ B.T, amp)
    prior_vol = np.concatenate((all_sh[..., :2], thr), axis=-1)

    # Voxels: a fixed random draw inside the brain mask, plus one all-zero voxel.
    rng = np.random.default_rng(0)
    inside = np.argwhere(mask > 0)
    idx = [tuple(int(v) for v in ijk)
           for ijk in inside[rng.choice(len(inside), N_VOXELS, replace=False)]]
    n_coef = all_sh.shape[-1]
    signals = np.stack([data[ijk] for ijk in idx] + [np.zeros(data.shape[-1])])
    priors = np.stack([prior_vol[ijk] for ijk in idx] + [np.zeros(n_coef)])

    # Research QP step for these voxels (QpFitter_qp, as called by fit_qp).
    sr2 = np.stack([model.fitter_qp(s, priors, i, 1) for i, s in enumerate(signals)])
    csd = np.stack([all_sh[ijk] for ijk in idx]
                   + [model.fitter(np.zeros(data.shape[-1]))])

    # Denoising on a small block of WM coefficient volumes, both variants.
    block_sh = wm[BLOCK][..., :BLOCK_COEFFS]
    block_mask = mask[BLOCK]
    den_m, K_m, losses_m = calibrate_and_denoise(block_sh, block_mask, mask_volumes=True)
    den_u, K_u, losses_u = calibrate_and_denoise(block_sh, block_mask, mask_volumes=False)

    np.savez_compressed(
        HERE / "sherbrooke_msmt_reference.npz",
        bvals=bvals, bvecs=bvecs, rwm=rwm, rgm=rgm, rcsf=rcsf,
        response=response.response,
        voxel_index=np.array(idx), signals=signals, msmt_csd=csd,
        den_wm=np.stack([den[ijk] for ijk in idx]),
        thr_wm=np.stack([thr[ijk] for ijk in idx]),
        priors=priors, sr2=sr2,
        full_best_K=best_K, full_losses=losses,
        block_sh=block_sh, block_mask=block_mask,
        block_den_masked=den_m, block_best_K_masked=K_m, block_losses_masked=losses_m,
        block_den_unmasked=den_u, block_best_K_unmasked=K_u, block_losses_unmasked=losses_u,
    )
    print("best K: crop", best_K, " block masked", K_m, " block unmasked", K_u)


if __name__ == "__main__":
    main()
