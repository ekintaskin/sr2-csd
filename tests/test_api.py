"""Fast checks of the public API on a small crop of the HARDI phantom."""

from pathlib import Path

import numpy as np
import pytest
from dipy.core.gradients import gradient_table
from dipy.io.image import load_nifti

from sr2csd import MRtrixCSDModel, SR2CSDModel, convert_sh_descoteaux_tournier

ROOT = Path(__file__).resolve().parents[1]
HARDI = ROOT / "data" / "hardi"
CROP = (slice(20, 28), slice(20, 28), slice(24, 27))


@pytest.fixture(scope="module")
def setup():
    with np.load(ROOT / "tests" / "data" / "hardi_reference.npz") as f:
        response = (f["response_evals"], float(f["response_s0"]))
    bvals = np.loadtxt(HARDI / "hardi-scheme.bval", dtype=float)
    bvecs = np.loadtxt(HARDI / "hardi-scheme.bvec", dtype=float)
    data, _ = load_nifti(str(HARDI / "denoised_hardi_SNR-20.nii.gz"))
    mask, _ = load_nifti(str(HARDI / "mask.nii"))
    return gradient_table(bvals, bvecs=bvecs), response, data[CROP], mask[CROP]


def test_full_pipeline_runs(setup):
    gtab, response, data, mask = setup
    model = SR2CSDModel(gtab, response, sh_order=8, rho=1.0, denoise_mask=mask,
                        denoise_k_range=[0.5, 1.0, 2.0])
    sh = model.fit(data).shm_coeff
    assert sh.shape == data.shape[:-1] + (45,)
    assert np.all(np.isfinite(sh))
    # The QP enforces non-negative amplitudes on the constraint sphere.
    assert (np.einsum("ij,...j->...i", model.B_reg, sh) > -1e-8).all()


def test_single_voxel_and_volume_agree(setup):
    gtab, response, data, _ = setup
    model = MRtrixCSDModel(gtab, response, sh_order=8)
    vol = model.fit(data).shm_coeff
    np.testing.assert_allclose(model.fit(data[1, 2, 0]).shm_coeff, vol[1, 2, 0])


def test_mask_skips_voxels(setup):
    gtab, response, data, _ = setup
    mask = np.zeros(data.shape[:-1], dtype=bool)
    mask[0, 0, 0] = True
    sh = MRtrixCSDModel(gtab, response, sh_order=8).fit(data, mask=mask).shm_coeff
    assert np.any(sh[0, 0, 0]) and not np.any(sh[1:])


def test_tau_has_no_effect(setup):
    gtab, response, data, _ = setup
    a = MRtrixCSDModel(gtab, response, sh_order=8, tau=0.1).fit(data).shm_coeff
    b = MRtrixCSDModel(gtab, response, sh_order=8, tau=0.5).fit(data).shm_coeff
    np.testing.assert_array_equal(a, b)


def test_zero_signal_gives_zero_fod(setup):
    gtab, response, data, _ = setup
    model = SR2CSDModel(gtab, response, sh_order=8, rho=1.0, use_prior_pipeline=False)
    assert not np.any(model.fit(np.zeros(data.shape[-1])).shm_coeff)


def test_fit_with_prior_checks_shape(setup):
    gtab, response, data, _ = setup
    model = SR2CSDModel(gtab, response, sh_order=8, rho=1.0)
    with pytest.raises(ValueError, match="prior_sh must have shape"):
        model.fit_with_prior(data, np.zeros(data.shape[:-1] + (44,)))


def test_sh_basis_conversion_is_an_involution():
    sh = np.random.default_rng(0).standard_normal((3, 91))
    np.testing.assert_array_equal(
        convert_sh_descoteaux_tournier(convert_sh_descoteaux_tournier(sh)), sh)


def test_parallel_fit_matches_serial(setup):
    gtab, response, data, mask = setup
    model = SR2CSDModel(gtab, response, sh_order=8, rho=1.0, denoise_mask=mask,
                        denoise_k_range=[0.5, 1.0, 2.0])
    serial = model.fit(data, mask=mask)
    parallel = model.fit(data, mask=mask, n_jobs=2)
    np.testing.assert_array_equal(parallel.shm_coeff, serial.shm_coeff)
    assert parallel[0, 0, 0].model is model


def test_n_jobs_zero_is_rejected(setup):
    gtab, response, data, _ = setup
    with pytest.raises(ValueError, match="n_jobs"):
        MRtrixCSDModel(gtab, response, sh_order=8).fit(data, n_jobs=0)

