"""Run CSD and SR²-CSD on DIPY's Sherbrooke 3-shell dataset (b=3500 shell only).

Usage (after ``pip install -e .``)::

    python scripts/run_sherbrooke_ssst.py [--out-dir results/sherbrooke] [--n-jobs N]

The dataset is downloaded by DIPY on first use. Writes ``brain_mask.nii.gz``,
``csd12.nii.gz`` and ``sr2csd.nii.gz`` (FOD SH coefficients in the MRtrix3 /
tournier07 basis).
"""

import argparse
import os
import ssl
from pathlib import Path
from urllib.error import URLError

# MP-PCA runs many small eigendecompositions, which multithreaded BLAS makes
# many times slower (13 h instead of minutes on Sherbrooke with 24 cores). Use
# one BLAS thread unless the caller set these variables. Must precede numpy.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.denoise.localpca import mppca
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, save_nifti
from dipy.reconst.csdeconv import response_from_mask_ssst
from dipy.segment.mask import median_otsu

from sr2csd import MRtrixCSDModel, SR2CSDModel, select_voxel
from sr2csd.utils.sh_basis import convert_sh_descoteaux_tournier

ROOT = Path(__file__).resolve().parents[1]

LMAX = 12
CSD_PARAMS = dict(sh_order=LMAX, tau=0.1, convergence=30, eta=1.0)


def fetch_sherbrooke():
    """Download the dataset, falling back to certifi's CA bundle on SSL errors."""
    try:
        return get_fnames("sherbrooke_3shell")
    except URLError:
        # Some Python installs (e.g. python.org builds on macOS) lack a
        # trusted system CA bundle.
        import certifi

        ssl._create_default_https_context = lambda: ssl.create_default_context(
            cafile=certifi.where()
        )
        return get_fnames("sherbrooke_3shell")


def main(out_dir, n_jobs):
    out_dir.mkdir(parents=True, exist_ok=True)

    fraw, fbval, fbvec = fetch_sherbrooke()
    data_noisy, affine = load_nifti(fraw)
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    bvecs[:, 0] *= -1  # flip x to match the image orientation

    # Brain mask from the b=0 volumes.
    b0_data = data_noisy[..., np.where(bvals == 0)]
    _, mask = median_otsu(b0_data, median_radius=2, numpass=1)
    mask = mask[:, :, :, 0, 0]
    save_nifti(str(out_dir / "brain_mask.nii.gz"), mask.astype(np.uint8), affine)

    # Denoise (MP-PCA), then keep the b=0 and b=3500 volumes (single shell).
    data = mppca(data_noisy, patch_radius=2)
    sel_b = np.logical_or(bvals == 0, bvals == 3500)
    data = data[..., sel_b]
    gtab = gradient_table(bvals[sel_b], bvecs=bvecs[sel_b])

    response_mask = select_voxel(gtab, data, roi_radii=10, voxel_nb=200)
    response, _ = response_from_mask_ssst(gtab, data, response_mask)

    csd_fit = MRtrixCSDModel(gtab, response, **CSD_PARAMS).fit(data, n_jobs=n_jobs)
    save_nifti(str(out_dir / f"csd{LMAX}.nii.gz"),
               convert_sh_descoteaux_tournier(csd_fit.shm_coeff), affine)

    sr2csd = SR2CSDModel(gtab, response, rho=1.0, denoise_mask=mask, **CSD_PARAMS)
    sr2csd_fit = sr2csd.fit(data, n_jobs=n_jobs)
    save_nifti(str(out_dir / "sr2csd.nii.gz"),
               convert_sh_descoteaux_tournier(sr2csd_fit.shm_coeff), affine)

    print(f"Done. FODs ({sr2csd_fit.shm_coeff.shape}) written to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "sherbrooke")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="processes for the voxel-wise fits (default: one per CPU)")
    args = parser.parse_args()
    main(args.out_dir, args.n_jobs)
