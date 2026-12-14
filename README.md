# SR²-CSD: Spatially Regularized Super-Resolved Constrained Spherical Deconvolution

This repository provides a reference implementation of **SR²-CSD**, a spatially
regularized extension of super-resolved constrained spherical deconvolution
(CSD) of diffusion MRI data.

SR²-CSD incorporates a spatial prior into the classical CSD framework to improve
the stability, spatial coherence, and reproducibility of fiber orientation
distribution (FOD) estimation, while preserving angular super-resolution.

![FODs of super-resolved CSD and SR²-CSD on the HARDI phantom](docs/hardi_csd_vs_sr2csd.png)

*FODs estimated with super-resolved CSD (middle) and SR²-CSD (right) in a region
of crossing fibers of the HARDI phantom (left: fiber mask of the slice, with the
region in red). From the [tutorial notebook](examples/tutorial_hardi.ipynb).*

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

or, to run the tutorial and the example scripts, from a clone:
```bash
git clone https://github.com/ekintaskin/sr2-csd.git
cd sr2-csd
pip install -e ".[examples]"
```

Requires Python ≥ 3.11 and DIPY ≥ 1.7. CI tests Python 3.11–3.14 with the
latest dependencies, plus the oldest supported DIPY, every week. The
`examples` extra adds Matplotlib and Jupyter.

---

## Tutorial

[`examples/tutorial_hardi.ipynb`](examples/tutorial_hardi.ipynb) walks through
SR²-CSD on the bundled HARDI phantom: denoising, response estimation, CSD and
SR²-CSD fits, FOD plots, the J-invariant calibration of the denoising strength,
and saving the FODs for MRtrix3. GitHub shows it with its outputs; running it
takes about 8 minutes.

---

## Usage

Single-shell, single-tissue, on the bundled HARDI phantom (run from the
repository root):
```python
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.denoise.localpca import mppca
from dipy.io.image import load_nifti
from dipy.reconst.csdeconv import response_from_mask_ssst
from sr2csd import SR2CSDModel, select_voxel

data, affine = load_nifti("data/hardi/data_DWIS_hardi-scheme_SNR-20.nii.gz")
mask, _ = load_nifti("data/hardi/mask.nii")
gtab = gradient_table(np.loadtxt("data/hardi/hardi-scheme.bval"),
                      bvecs=np.loadtxt("data/hardi/hardi-scheme.bvec"))
data = mppca(data, patch_radius=2)

# Single-fiber response from the 200 highest-FA voxels near the center.
response_mask = select_voxel(gtab, data, roi_radii=10, voxel_nb=200)
response, _ = response_from_mask_ssst(gtab, data, response_mask)

model = SR2CSDModel(gtab, response, sh_order=12, rho=1.0, convergence=30)
fit = model.fit(data, mask=mask)
fod_sh = fit.shm_coeff  # DIPY (descoteaux07) basis
```

`fit` runs the full method: CSD prior → TV denoising with J-invariant
calibration → non-negative projection → spatially regularized QP. The final
QP step is run on every voxel with a non-zero signal, so set the background
to zero (or mask the output) if it should be skipped.

Main parameters:

| Parameter | Meaning |
|---|---|
| `sh_order` | Maximal spherical harmonics order of the FODs. |
| `rho` | Weight of the spatial prior in the QP step. The paper uses `rho=1`. |
| `convergence` | Maximum number of iterations of the CSD solver for the prior. |
| `mask` (in `fit`) | Voxels where the CSD prior is fitted; also the default `denoise_mask`. |
| `denoise_mask` | Voxels used to estimate the noise level and calibrate the denoising strength `K`. |
| `denoise_k_range` | Candidate values of `K`, as multiples of the noise level. Default `np.arange(0.25, 5, 0.1)`. |
| `denoise_verbose` | Print the selected `K`. |
| `use_prior_pipeline` | If `False`, skip the denoising and projection: each voxel's own CSD estimate is its prior. |

`tau` is accepted for compatibility with DIPY's CSD model but has no effect:
as in MRtrix3, the CSD negativity threshold is 0. Use
`sr2csd.convert_sh_descoteaux_tournier` to convert the coefficients to the
MRtrix3 basis.

Multi-shell, multi-tissue (WM, GM, CSF), with responses estimated by DIPY
(`data`, `gtab` and `mask` of a multi-shell dataset; see
`scripts/run_sherbrooke_msmt.py` for a complete example):
```python
from dipy.core.gradients import unique_bvals_tolerance
from dipy.reconst.mcsd import (mask_for_response_msmt, multi_shell_fiber_response,
                               response_from_mask_msmt)
from sr2csd import MultiShellSR2CSDModel

mask_wm, mask_gm, mask_csf = mask_for_response_msmt(
    gtab, data, roi_radii=10, wm_fa_thr=0.7, gm_fa_thr=0.3, csf_fa_thr=0.15,
    gm_md_thr=0.001, csf_md_thr=0.0032)
response_wm, response_gm, response_csf = response_from_mask_msmt(
    gtab, data, mask_wm, mask_gm, mask_csf)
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

---

## Data

`data/hardi/` holds the numerical phantom of the
[HARDI Reconstruction Challenge 2013](http://hardi.epfl.ch/static/events/2013_ISBI/)
(ISBI 2013): 50 × 50 × 50 voxels with 27 fiber bundles, 64 gradient
directions at b = 3000 s/mm² plus one b = 0 image, and Rician noise at SNR 20.
If you use it, please also cite Daducci, A., Caruyer, E., Descoteaux, M.,
Thiran, J.-P., *HARDI Reconstruction Challenge 2013*, IEEE International
Symposium on Biomedical Imaging (ISBI), 2013.

| File | Content |
|---|---|
| `data_DWIS_hardi-scheme_SNR-20.nii.gz` | Noisy diffusion data |
| `denoised_hardi_SNR-20.nii.gz` | The same data after MP-PCA denoising (`mppca(data, patch_radius=2)`) |
| `hardi-scheme.bval`, `hardi-scheme.bvec` | Gradient table |
| `mask.nii` | Voxels containing fibers |

---

## Examples

```bash
python scripts/run_hardi_ssst.py        # bundled HARDI phantom (data/hardi), a few minutes
python scripts/run_sherbrooke_ssst.py   # DIPY's Sherbrooke dataset (downloaded), b=3500 shell
python scripts/run_sherbrooke_msmt.py   # Sherbrooke, all shells, multi-tissue
```

They write CSD and SR²-CSD FODs (MRtrix3 basis) to `results/`. The whole-brain
multi-shell run takes about an hour and 8 GB of memory. The scripts run with one BLAS
thread by default (`OMP_NUM_THREADS` etc. are set to 1 unless you set them):
DIPY's MP-PCA denoising is otherwise many times slower on multi-core machines.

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
