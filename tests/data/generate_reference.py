"""Generate ``hardi_reference.npz``: reference values for the regression tests.

The values come from the original research implementation of SR²-CSD (a DIPY
fork, branch ``regularized_super_csd``), *not* from this package, so the tests
check that the packaged code reproduces the published method.

It runs the full single-shell, single-tissue pipeline (as used for the paper)
on ``data/hardi`` and stores, for a few voxels and a small block, the inputs
and outputs of each stage. Regenerate only if the reference itself changes:

    PYTHONPATH=/path/to/research/dipy python tests/data/generate_reference.py

The research run used DIPY's CSD defaults (``tau=0.1``, ``convergence=50``),
``rho=1`` and the J-invariant K grid ``np.arange(0.25, 5, 0.1)``.
"""

import contextlib
import io
from pathlib import Path

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.io.image import load_nifti
from dipy.reconst.csdeconv import (
    ConstrainedSphericalDeconvModel,
    response_from_mask_ssst,
    select_voxel,
)
from skimage.restoration import calibrate_denoiser, denoise_tv_chambolle, estimate_sigma

import dipy.reconst.csdeconv as _csd

if not hasattr(_csd, "csdeconv_qp"):
    raise RuntimeError("Run with PYTHONPATH pointing at the SR²-CSD research DIPY fork.")

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "hardi"
K_GRID = np.arange(0.25, 5, 0.1)
N_VOXELS = 60
BLOCK = (slice(17, 33), slice(17, 33), slice(17, 33))  # 16^3 block for the denoising test
BLOCK_COEFFS = 4  # number of SH coefficient volumes kept in the block


def make_denoiser(mask):
    """Research TV-Chambolle denoiser (mask was hard-coded in the original)."""

    def denoise_tv_chambolle_K_4d(data_4d, K):
        denoised_sh = np.zeros(np.shape(data_4d))
        for v in range(data_4d.shape[3]):
            data_vol = np.squeeze(data_4d[:, :, :, v]) * mask
            nonzero_masked = data_vol[mask != 0]
            sigma_est = np.mean(estimate_sigma(nonzero_masked, channel_axis=None))
            denoised_sh[:, :, :, v] = denoise_tv_chambolle(
                data_vol, weight=K * sigma_est, eps=0.0002, max_num_iter=200,
                channel_axis=None)
        return denoised_sh

    return denoise_tv_chambolle_K_4d


def calibrate_and_denoise(sh, mask):
    denoise = make_denoiser(mask)
    _, (params, losses) = calibrate_denoiser(
        sh, denoise, denoise_parameters={"K": K_GRID}, extra_output=True)
    best_K = params[int(np.argmin(losses))]["K"]
    return denoise(sh, best_K), best_K, np.asarray(losses)


def main():
    data, _ = load_nifti(str(DATA / "denoised_hardi_SNR-20.nii.gz"))
    mask, _ = load_nifti(str(DATA / "mask.nii"))
    bvals = np.loadtxt(DATA / "hardi-scheme.bval", dtype=float)
    bvecs = np.loadtxt(DATA / "hardi-scheme.bvec", dtype=float)
    gtab = gradient_table(bvals, bvecs=bvecs)

    response_mask = select_voxel(gtab, data, roi_radii=10, voxel_nb=200)
    response, _ = response_from_mask_ssst(gtab, data, response_mask)

    csd_model = ConstrainedSphericalDeconvModel(gtab, response, sh_order=12)
    csd_sh = csd_model.fit(data).shm_coeff

    den_sh, best_K, losses = calibrate_and_denoise(csd_sh, mask)

    B = csd_model.B_reg
    amp = np.einsum("ij,xyzj->xyzi", B, den_sh)
    amp[amp < 0] = 0
    thr_sh = np.einsum("ij,xyzj->xyzi", np.linalg.inv(B.T @ B) @ B.T, amp)

    qp_model = ConstrainedSphericalDeconvModel(gtab, response, sh_order=12)
    qp_model.sh_coeff = thr_sh
    qp_model.rho = 1

    # Voxels: a fixed random draw inside the mask, plus one all-zero voxel.
    rng = np.random.default_rng(0)
    inside = np.argwhere(mask > 0)
    idx = inside[rng.choice(len(inside), N_VOXELS, replace=False)]
    idx = [tuple(int(v) for v in ijk) for ijk in idx]
    signals = np.stack([data[ijk] for ijk in idx] + [np.zeros(data.shape[-1])])
    priors = np.stack([thr_sh[ijk] for ijk in idx] + [np.zeros(B.shape[1])])

    # Per voxel, the research ``fit_qp`` calls ``csdeconv_qp`` on the DWI part
    # of the signal, or returns zeros for an all-zero voxel. Its multi-voxel
    # decorator can't fit a single voxel, so call the solver directly.
    dwi = ~gtab.b0s_mask
    sr2_sh = []
    with contextlib.redirect_stdout(io.StringIO()):  # research csdeconv_qp prints per voxel
        for s, p in zip(signals, priors):
            if np.sum(s[dwi]) != 0:
                sr2_sh.append(_csd.csdeconv_qp(s[dwi], p, qp_model.rho,
                                               qp_model._X, qp_model.B_reg))
            else:
                sr2_sh.append(np.zeros(B.shape[1]))
    sr2_sh = np.stack(sr2_sh)
    csd_vox = np.stack([csd_sh[ijk] for ijk in idx] + [np.zeros(B.shape[1])])

    # Denoising on a small block: calibration + denoise run from scratch on it.
    block_sh = csd_sh[BLOCK][..., :BLOCK_COEFFS]
    block_mask = mask[BLOCK]
    block_den, block_K, block_losses = calibrate_and_denoise(block_sh, block_mask)

    np.savez_compressed(
        HERE / "hardi_reference.npz",
        response_evals=response[0], response_s0=response[1],
        voxel_index=np.array(idx), signals=signals,
        csd_sh=csd_vox,
        den_sh=np.stack([den_sh[ijk] for ijk in idx]),
        thr_sh=np.stack([thr_sh[ijk] for ijk in idx]),
        priors=priors, sr2_sh=sr2_sh,
        full_best_K=best_K, full_losses=losses,
        block_sh=block_sh, block_mask=block_mask,
        block_den=block_den, block_best_K=block_K, block_losses=block_losses,
    )
    print("best K (full volume):", best_K, " best K (block):", block_K)


if __name__ == "__main__":
    main()
