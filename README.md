# SR²-CSD: Spatially Regularized Super-Resolved Constrained Spherical Deconvolution

This repository provides a reference implementation of **SR²-CSD**, a spatially
regularized extension of super-resolved constrained spherical deconvolution
(CSD) of diffusion MRI data.

SR²-CSD incorporates a spatial prior into the classical CSD framework to improve
the stability, spatial coherence, and reproducibility of fiber orientation
distribution (FOD) estimation, while preserving angular super-resolution.

---

## Method overview

Standard CSD estimates FODs independently in each voxel, relying solely on
non-negativity constraints for regularization. While Super-CSD enables higher
angular resolution by increasing the spherical harmonic order, it is more
sensitive to noise and often produces spatially incoherent FODs.

SR²-CSD addresses this limitation by:
- Constructing a **spatial prior** from a Total Variation denoised Super-CSD solution
- Automatically calibrating the denoising strength using a **self-supervised J-invariant denoising approach**
- Solving a **quadratic programming problem** that balances data fidelity,
  spatial regularity, and non-negativity constraints

This formulation stabilizes super-resolved FOD estimation and improves angular
accuracy, spatial coherence, and test–retest reproducibility.

---

## Compatibility

- Compatible with **single-shell / multi-shell** and **single-tissue / multi-tissue** variants
- Implemented on top of **DIPY**, enabling integration with existing pipelines

---

## Install
```bash
pip install git+https://github.com/ekintaskin/sr2-csd.git
```

or, to run the example scripts and tests, from a clone:
```bash
git clone https://github.com/ekintaskin/sr2-csd.git
cd sr2-csd
pip install -e ".[dev]"
```

Requires Python ≥ 3.11 and DIPY ≥ 1.7. CI tests Python 3.11–3.14 with the
latest dependencies, plus the oldest supported DIPY, every week.

Dependencies include `dipy`, `scikit-image`, and `PyWavelets`. The default
`SR2CSDModel.fit(...)` pipeline uses TV-Chambolle denoising via scikit-image,
which depends on PyWavelets for sigma estimation.

If you want to skip the denoising pipeline, set:
```python
SR2CSDModel(..., use_prior_pipeline=False)
```

---

## Minimal usage

Single-shell, single-tissue:
```python
from sr2csd import SR2CSDModel

model = SR2CSDModel(
    gtab,
    response,
    sh_order=12,
    rho=1.0,
    tau=0.1,
    convergence=30,
    eta=1.0,
)
fit = model.fit(data, mask=mask)
fod_sh = fit.shm_coeff  # DIPY (descoteaux07) basis
```

`fit` runs the full method: CSD prior → TV denoising with J-invariant
calibration → non-negative projection → spatially regularized QP. The `mask`
limits the CSD prior and the denoising; pass `denoise_mask=...` to use a
different mask for denoising. Use `sr2csd.convert_sh_descoteaux_tournier` to
convert the coefficients to the MRtrix3 basis.

`tau` is accepted for compatibility with DIPY's CSD model but has no effect:
as in MRtrix3, the CSD negativity threshold is 0.

Multi-shell, multi-tissue (WM, GM, CSF):
```python
from dipy.core.gradients import unique_bvals_tolerance
from dipy.reconst.mcsd import multi_shell_fiber_response
from sr2csd import MultiShellSR2CSDModel

response = multi_shell_fiber_response(
    8, bvals=unique_bvals_tolerance(gtab.bvals),
    wm_rf=response_wm, gm_rf=response_gm, csf_rf=response_csf)

model = MultiShellSR2CSDModel(gtab, response, sh_order=8, rho=1.0)
fit = model.fit(data, mask=mask)
fod_sh = fit.shm_coeff                 # WM FOD
fractions = fit.volume_fractions       # CSF, GM, WM
```

Here the prior comes from multi-shell multi-tissue CSD (`MultiShellCSDModel`,
solved with quadprog). Only the WM FOD is denoised and projected; the final QP
fits all tissues, with the GM and CSF values from MSMT-CSD as their prior.

By default the SH volumes are multiplied by the denoising mask before TV
denoising; with `denoise_mask_volumes=False` the mask is only used to
estimate the noise level.

To fit the voxels in parallel, pass `n_jobs` to `fit` (`-1` uses one process per
CPU). Each voxel is fitted exactly as in the serial loop, so the results are the
same, bit for bit:
```python
fit = model.fit(data, mask=mask, n_jobs=-1)
```
In a script, put this code under `if __name__ == "__main__":`, as Python's
`multiprocessing` requires. Notebooks need nothing special.

---

## Examples

```bash
python scripts/run_hardi_ssst.py        # bundled HARDI phantom (data/hardi)
python scripts/run_sherbrooke_ssst.py   # DIPY's Sherbrooke dataset (downloaded), b=3500 shell
python scripts/run_sherbrooke_msmt.py   # Sherbrooke, all shells, multi-tissue
```

They write CSD and SR²-CSD FODs (MRtrix3 basis) to `results/`. The whole-brain
multi-shell run takes about an hour and 8 GB of memory. The scripts run with one BLAS
thread by default (`OMP_NUM_THREADS` etc. are set to 1 unless you set them):
DIPY's MP-PCA denoising is otherwise many times slower on multi-core machines.

---

## Tests

```bash
pip install -e ".[dev]"
pytest
```

`tests/test_reference.py` (single-shell, HARDI phantom) and
`tests/test_reference_msmt.py` (multi-shell, multi-tissue, Sherbrooke) check
each stage against values computed with the original research implementation
used for the paper. The reference values are in `tests/data/*.npz`, produced
by the `tests/data/generate_reference*.py` scripts. Running the tests does not
need the research code; only regenerating the reference values does.

---

## Status

Version 0.2.0 implements the method as published, for single-shell
single-tissue and multi-shell multi-tissue data, and can fit the voxels in
parallel. The API may still change in
later versions; changes will be listed in the GitHub releases.

---

## Citation

> Taskin, E., Girard, G., Haro, J. L. V., Rafael-Patiño, J.,
> Garyfallidis, E., Thiran, J. P., Canales-Rodríguez, E. J.,
> *Spatially regularized super-resolved constrained spherical deconvolution (SR²-CSD) of diffusion MRI data*,
> NeuroImage, vol. 325, 2026, 121656.
> https://doi.org/10.1016/j.neuroimage.2025.121656

---

## License
This project is released under the BSD 3-Clause License.
