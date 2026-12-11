"""Multi-shell regression tests against the original research implementation.

``data/sherbrooke_msmt_reference.npz`` holds inputs and outputs of each stage
of the multi-shell, multi-tissue pipeline, computed with the research code
(see ``data/generate_reference_msmt.py``) on a crop of DIPY's Sherbrooke
3-shell dataset.
"""

from pathlib import Path

import numpy as np
import pytest
from dipy.core.gradients import gradient_table, unique_bvals_tolerance
from dipy.reconst.mcsd import multi_shell_fiber_response

from sr2csd import (
    MultiShellCSDModel,
    MultiShellSR2CSDModel,
    calibrate_and_denoise_tv_chambolle_4d,
    project_sh_coeffs_nonneg,
)

ROOT = Path(__file__).resolve().parents[1]
LMAX = 8
K_GRID = np.arange(0.25, 5, 0.1)
TOL = dict(rtol=1e-7, atol=1e-10)


@pytest.fixture(scope="module")
def ref():
    with np.load(ROOT / "tests" / "data" / "sherbrooke_msmt_reference.npz") as f:
        return dict(f)


@pytest.fixture(scope="module")
def gtab(ref):
    return gradient_table(ref["bvals"], bvecs=ref["bvecs"])


@pytest.fixture(scope="module")
def response(ref, gtab):
    return multi_shell_fiber_response(
        LMAX,
        bvals=unique_bvals_tolerance(gtab.bvals),
        wm_rf=ref["rwm"], gm_rf=ref["rgm"], csf_rf=ref["rcsf"],
    )


def test_response(ref, response):
    np.testing.assert_allclose(response.response, ref["response"], **TOL)


def test_msmt_csd(ref, gtab, response):
    sh = MultiShellCSDModel(gtab, response, LMAX).fit(ref["signals"]).all_shm_coeff
    np.testing.assert_allclose(sh, ref["msmt_csd"], **TOL)


@pytest.mark.parametrize("variant", ["masked", "unmasked"])
def test_denoising(ref, variant):
    den, best, _, losses = calibrate_and_denoise_tv_chambolle_4d(
        ref["block_sh"], K_range=K_GRID, mask=ref["block_mask"],
        mask_volumes=(variant == "masked"))
    assert best["K"] == pytest.approx(float(ref[f"block_best_K_{variant}"]))
    np.testing.assert_allclose(losses, ref[f"block_losses_{variant}"], **TOL)
    np.testing.assert_allclose(den, ref[f"block_den_{variant}"], **TOL)


def test_projection(ref, gtab, response):
    model = MultiShellCSDModel(gtab, response, LMAX)
    B_wm = model.B_reg[model.n_iso:, model.n_iso:]
    thr = project_sh_coeffs_nonneg(ref["den_wm"], B_wm, threshold=0.0)
    np.testing.assert_allclose(thr, ref["thr_wm"], **TOL)


def test_qp(ref, gtab, response):
    model = MultiShellSR2CSDModel(gtab, response, LMAX, rho=1.0)
    sh = model.fit_with_prior(ref["signals"], ref["priors"]).all_shm_coeff
    np.testing.assert_allclose(sh, ref["sr2"], **TOL)


def test_pipeline_on_block(ref, gtab, response):
    """The full model runs on a small volume and returns consistent outputs."""
    signals = ref["signals"][:60].reshape(3, 4, 5, -1)
    model = MultiShellSR2CSDModel(gtab, response, LMAX, rho=1.0,
                                  denoise_k_range=[0.5, 1.0, 2.0])
    fit = model.fit(signals)
    n_wm = (LMAX + 1) * (LMAX + 2) // 2
    assert fit.all_shm_coeff.shape == (3, 4, 5, 2 + n_wm)
    np.testing.assert_array_equal(fit.shm_coeff, fit.all_shm_coeff[..., 2:])
    assert fit.volume_fractions.shape == (3, 4, 5, 3)
    # Non-negativity of tissue fractions and WM FOD amplitudes.
    assert (np.einsum("ij,...j->...i", model.B_reg, fit.all_shm_coeff) > -1e-8).all()


def test_parallel_fit_matches_serial(ref, gtab, response):
    signals = ref["signals"][:60].reshape(3, 4, 5, -1)
    model = MultiShellSR2CSDModel(gtab, response, LMAX, rho=1.0,
                                  denoise_k_range=[0.5, 1.0, 2.0])
    serial = model.fit(signals)
    parallel = model.fit(signals, n_jobs=2)
    np.testing.assert_array_equal(parallel.all_shm_coeff, serial.all_shm_coeff)
    np.testing.assert_array_equal(parallel.volume_fractions, serial.volume_fractions)
