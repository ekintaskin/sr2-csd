"""Fast checks of the multi-shell, multi-tissue models on simulated signals."""

import numpy as np
import pytest
from dipy.core.gradients import gradient_table, unique_bvals_tolerance
from dipy.data import get_sphere
from dipy.reconst.mcsd import multi_shell_fiber_response
from dipy.sims.voxel import multi_tensor

from sr2csd import MultiShellCSDModel, MultiShellSR2CSDModel

LMAX = 8
SHAPE = (3, 4, 5)


def _tissue_rf(evals, s0, n_shells=3):
    return np.array([[*evals, s0]] * n_shells)


@pytest.fixture(scope="module")
def setup():
    dirs = get_sphere(name="repulsion100").vertices
    bvals = np.concatenate([np.zeros(3)] + [np.full(len(dirs), b) for b in (1000, 2000, 3500)])
    bvecs = np.concatenate([np.zeros((3, 3))] + [dirs] * 3)
    gtab = gradient_table(bvals, bvecs=bvecs)

    response = multi_shell_fiber_response(
        LMAX,
        bvals=unique_bvals_tolerance(gtab.bvals),
        wm_rf=_tissue_rf([1.7e-3, 3e-4, 3e-4], 300.0),
        gm_rf=_tissue_rf([8e-4, 8e-4, 8e-4], 400.0),
        csf_rf=_tissue_rf([3e-3, 3e-3, 3e-3], 400.0),
    )

    # Two crossing fibres plus grey matter and CSF, with varying fractions.
    rng = np.random.default_rng(0)
    mevals = np.array([[1.7e-3, 3e-4, 3e-4], [1.7e-3, 3e-4, 3e-4],
                       [8e-4, 8e-4, 8e-4], [3e-3, 3e-3, 3e-3]])
    data = np.empty(SHAPE + (len(bvals),))
    for idx in np.ndindex(SHAPE):
        f = rng.dirichlet([4, 4, 1, 1]) * 100
        angles = [(0, 0), (90, rng.uniform(30, 90)), (0, 0), (0, 0)]
        signal, _ = multi_tensor(gtab, mevals, S0=300, angles=angles,
                                 fractions=f, snr=None)
        data[idx] = signal + rng.normal(0, 10, signal.shape)
    return gtab, response, data


def test_msmt_csd_runs(setup):
    gtab, response, data = setup
    fit = MultiShellCSDModel(gtab, response, LMAX).fit(data)
    assert np.all(np.isfinite(fit.all_shm_coeff))


def test_pipeline_on_block(setup):
    gtab, response, data = setup
    model = MultiShellSR2CSDModel(gtab, response, LMAX, rho=1.0,
                                  denoise_k_range=[0.5, 1.0, 2.0])
    fit = model.fit(data)
    n_wm = (LMAX + 1) * (LMAX + 2) // 2
    assert fit.all_shm_coeff.shape == SHAPE + (2 + n_wm,)
    np.testing.assert_array_equal(fit.shm_coeff, fit.all_shm_coeff[..., 2:])
    assert fit.volume_fractions.shape == SHAPE + (3,)
    # Non-negativity of tissue fractions and WM FOD amplitudes.
    assert (np.einsum("ij,...j->...i", model.B_reg, fit.all_shm_coeff) > -1e-8).all()


def test_parallel_fit_matches_serial(setup):
    gtab, response, data = setup
    model = MultiShellSR2CSDModel(gtab, response, LMAX, rho=1.0,
                                  denoise_k_range=[0.5, 1.0, 2.0])
    serial = model.fit(data)
    parallel = model.fit(data, n_jobs=2)
    np.testing.assert_array_equal(parallel.all_shm_coeff, serial.all_shm_coeff)
    np.testing.assert_array_equal(parallel.volume_fractions, serial.volume_fractions)
