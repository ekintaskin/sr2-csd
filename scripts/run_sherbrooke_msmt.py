"""Run MSMT-CSD and multi-shell SR²-CSD on DIPY's Sherbrooke 3-shell dataset.

Usage (after ``pip install -e .``)::

    python scripts/run_sherbrooke_msmt.py [--out-dir results/sherbrooke_msmt] [--n-jobs N]

The dataset is downloaded by DIPY on first use. Writes ``brain_mask.nii.gz``,
the WM FODs ``msmt_csd.nii.gz`` and ``sr2csd.nii.gz`` (SH coefficients in the
MRtrix3 / tournier07 basis), and ``sr2csd_volume_fractions.nii.gz`` (CSF, GM,
WM).
"""

import argparse
import os
from pathlib import Path

# MP-PCA runs many small eigendecompositions, which multithreaded BLAS makes
# many times slower (13 h instead of minutes on Sherbrooke with 24 cores). Use
# one BLAS thread unless the caller set these variables. Must precede numpy.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from dipy.core.gradients import gradient_table, unique_bvals_tolerance
from dipy.denoise.localpca import mppca
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, save_nifti
from dipy.reconst.mcsd import (
    mask_for_response_msmt,
    multi_shell_fiber_response,
    response_from_mask_msmt,
)
from dipy.segment.mask import median_otsu
from run_sherbrooke_ssst import fetch_sherbrooke

from sr2csd import MultiShellCSDModel, MultiShellSR2CSDModel, convert_sh_descoteaux_tournier

ROOT = Path(__file__).resolve().parents[1]

LMAX = 8


def main(out_dir, n_jobs):
    out_dir.mkdir(parents=True, exist_ok=True)

    fraw, fbval, fbvec = fetch_sherbrooke()
    data_noisy, affine = load_nifti(fraw)
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    bvecs[:, 0] *= -1  # flip x to match the image orientation
    gtab = gradient_table(bvals, bvecs=bvecs)

    # Brain mask from the b=0 volumes.
    b0_data = data_noisy[..., np.where(bvals == 0)]
    _, mask = median_otsu(b0_data, median_radius=2, numpass=1)
    mask = mask[:, :, :, 0, 0]
    save_nifti(str(out_dir / "brain_mask.nii.gz"), mask.astype(np.uint8), affine)

    # Denoise (MP-PCA). All shells are used.
    data = mppca(data_noisy, patch_radius=2)

    # Multi-tissue responses (WM, GM, CSF) from FA/MD-based tissue masks.
    mask_wm, mask_gm, mask_csf = mask_for_response_msmt(
        gtab, data, roi_radii=10, wm_fa_thr=0.7, gm_fa_thr=0.3, csf_fa_thr=0.15,
        gm_md_thr=0.001, csf_md_thr=0.0032)
    response_wm, response_gm, response_csf = response_from_mask_msmt(
        gtab, data, mask_wm, mask_gm, mask_csf)
    response = multi_shell_fiber_response(
        LMAX, bvals=unique_bvals_tolerance(gtab.bvals),
        wm_rf=response_wm, gm_rf=response_gm, csf_rf=response_csf)

    # Zero the background so that voxels outside the brain are skipped.
    data = data * mask[..., None]

    msmt_fit = MultiShellCSDModel(gtab, response, LMAX).fit(data, mask=mask, n_jobs=n_jobs)
    save_nifti(str(out_dir / "msmt_csd.nii.gz"),
               convert_sh_descoteaux_tournier(msmt_fit.shm_coeff), affine)

    model = MultiShellSR2CSDModel(gtab, response, LMAX, rho=1.0, denoise_mask=mask)
    fit = model.fit(data, mask=mask, n_jobs=n_jobs)
    save_nifti(str(out_dir / "sr2csd.nii.gz"),
               convert_sh_descoteaux_tournier(fit.shm_coeff), affine)
    save_nifti(str(out_dir / "sr2csd_volume_fractions.nii.gz"),
               fit.volume_fractions, affine)

    print(f"Done. FODs ({fit.shm_coeff.shape}) written to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "sherbrooke_msmt")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="processes for the voxel-wise fits (default: one per CPU)")
    args = parser.parse_args()
    main(args.out_dir, args.n_jobs)
