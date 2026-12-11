"""Run CSD and SR²-CSD on the bundled HARDI phantom (single shell, single tissue).

Usage (after ``pip install -e .``)::

    python scripts/run_hardi_ssst.py [--out-dir results/hardi] [--n-jobs N]

Writes ``csd12.nii.gz`` and ``sr2csd.nii.gz`` (FOD SH coefficients in the
MRtrix3 / tournier07 basis, viewable with ``mrview``).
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
from dipy.core.gradients import gradient_table
from dipy.denoise.localpca import mppca
from dipy.io.image import load_nifti, save_nifti
from dipy.reconst.csdeconv import response_from_mask_ssst

from sr2csd import MRtrixCSDModel, SR2CSDModel, select_voxel
from sr2csd.utils.sh_basis import convert_sh_descoteaux_tournier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hardi"

LMAX = 12
CSD_PARAMS = dict(sh_order=LMAX, tau=0.1, convergence=30, eta=1.0)


def main(out_dir, n_jobs):
    out_dir.mkdir(parents=True, exist_ok=True)

    data_noisy, affine = load_nifti(str(DATA / "data_DWIS_hardi-scheme_SNR-20.nii.gz"))
    bvals = np.loadtxt(DATA / "hardi-scheme.bval", dtype=float)
    bvecs = np.loadtxt(DATA / "hardi-scheme.bvec", dtype=float)
    gtab = gradient_table(bvals, bvecs=bvecs)
    mask, _ = load_nifti(str(DATA / "mask.nii"))

    # 1) Denoise the diffusion data (MP-PCA).
    data = mppca(data_noisy, patch_radius=2)

    # 2) Single-fiber response from the 200 highest-FA voxels near the center.
    response_mask = select_voxel(gtab, data, roi_radii=10, voxel_nb=200)
    response, _ = response_from_mask_ssst(gtab, data, response_mask)

    # 3) Standard (super-resolved) CSD, for comparison.
    csd_fit = MRtrixCSDModel(gtab, response, **CSD_PARAMS).fit(data, n_jobs=n_jobs)
    save_nifti(str(out_dir / f"csd{LMAX}.nii.gz"),
               convert_sh_descoteaux_tournier(csd_fit.shm_coeff), affine)

    # 4) SR²-CSD: CSD prior -> TV denoising (J-invariant calibration inside
    #    `mask`) -> non-negative projection -> spatially regularized QP.
    sr2csd = SR2CSDModel(gtab, response, rho=1.0, denoise_mask=mask, **CSD_PARAMS)
    sr2csd_fit = sr2csd.fit(data, n_jobs=n_jobs)
    save_nifti(str(out_dir / "sr2csd.nii.gz"),
               convert_sh_descoteaux_tournier(sr2csd_fit.shm_coeff), affine)

    print(f"Done. FODs ({sr2csd_fit.shm_coeff.shape}) written to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "hardi")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="processes for the voxel-wise fits (default: one per CPU)")
    args = parser.parse_args()
    main(args.out_dir, args.n_jobs)
