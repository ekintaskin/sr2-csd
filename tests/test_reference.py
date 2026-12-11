"""Regression tests against the original research implementation.

``data/hardi_reference.npz`` holds inputs and outputs of each stage of the
pipeline, computed with the research code (see ``data/generate_reference.py``).
Each test runs one stage of this package on the same inputs and checks that
the result matches to numerical precision.
"""

from pathlib import Path

import numpy as np
import pytest
from dipy.core.gradients import gradient_table
from dipy.io.image import load_nifti
from dipy.reconst.csdeconv import response_from_mask_ssst

from sr2csd import (
    MRtrixCSDModel,
    SR2CSDModel,
    calibrate_and_denoise_tv_chambolle_4d,
    project_sh_coeffs_nonneg,
    select_voxel,
)

ROOT = Path(__file__).resolve().parents[1]
HARDI = ROOT / "data" / "hardi"
# Settings of the research run (DIPY CSD defaults, rho=1).
PARAMS = dict(sh_order=12, tau=0.1, convergence=50, eta=1.0)
TOL = dict(rtol=1e-7, atol=1e-10)


@pytest.fixture(scope="module")
def ref():
    with np.load(ROOT / "tests" / "data" / "hardi_reference.npz") as f:
        return dict(f)


@pytest.fixture(scope="module")
def gtab():
    bvals = np.loadtxt(HARDI / "hardi-scheme.bval", dtype=float)
    bvecs = np.loadtxt(HARDI / "hardi-scheme.bvec", dtype=float)
    return gradient_table(bvals, bvecs=bvecs)


@pytest.fixture(scope="module")
def response(ref):
    return ref["response_evals"], float(ref["response_s0"])


def test_response(ref, gtab):
    data, _ = load_nifti(str(HARDI / "denoised_hardi_SNR-20.nii.gz"))
    response_mask = select_voxel(gtab, data, roi_radii=10, voxel_nb=200)
    (evals, s0), _ = response_from_mask_ssst(gtab, data, response_mask)
    np.testing.assert_allclose(evals, ref["response_evals"], **TOL)
    assert s0 == pytest.approx(float(ref["response_s0"]))


def test_csd(ref, gtab, response):
    sh = MRtrixCSDModel(gtab, response, **PARAMS).fit(ref["signals"]).shm_coeff
    np.testing.assert_allclose(sh, ref["csd_sh"], **TOL)


def test_denoising(ref):
    den, best, _, losses = calibrate_and_denoise_tv_chambolle_4d(
        ref["block_sh"], K_range=np.arange(0.25, 5, 0.1), mask=ref["block_mask"])
    assert best["K"] == pytest.approx(float(ref["block_best_K"]))
    np.testing.assert_allclose(losses, ref["block_losses"], **TOL)
    np.testing.assert_allclose(den, ref["block_den"], **TOL)


def test_projection(ref, gtab, response):
    B_reg = MRtrixCSDModel(gtab, response, **PARAMS).B_reg
    thr = project_sh_coeffs_nonneg(ref["den_sh"], B_reg, threshold=0.0)
    np.testing.assert_allclose(thr, ref["thr_sh"], **TOL)


def test_qp(ref, gtab, response):
    model = SR2CSDModel(gtab, response, rho=1.0, **PARAMS)
    sh = model.fit_with_prior(ref["signals"], ref["priors"]).shm_coeff
    np.testing.assert_allclose(sh, ref["sr2_sh"], **TOL)
