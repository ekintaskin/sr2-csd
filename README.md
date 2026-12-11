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
pip install -e .
```

Requires Python ≥ 3.10 and DIPY ≥ 1.7. CI tests Python 3.10–3.14 with the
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

---

## Examples

```bash
python scripts/run_hardi_ssst.py        # bundled HARDI phantom (data/hardi)
python scripts/run_sherbrooke_ssst.py   # DIPY's Sherbrooke dataset (downloaded)
```

Both write CSD and SR²-CSD FODs (MRtrix3 basis) to `results/`.

---

## Tests

```bash
pip install -e ".[dev]"
pytest
```

`tests/test_reference.py` checks each stage against values computed with the
original research implementation used for the paper
(`tests/data/hardi_reference.npz`, produced by
`tests/data/generate_reference.py`).

---

## Status

This repository is under active development.
The **method is finalized and published**, but the software API may evolve.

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
