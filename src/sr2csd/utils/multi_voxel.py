"""Multi-voxel fitting (adapted from ``dipy.reconst.multi_voxel``).

Unlike DIPY's decorator, the wrapped single-voxel fit also receives the voxel
index, so it can look up per-voxel inputs such as the SR²-CSD prior. Voxels
can be fitted in parallel processes (``n_jobs``); each voxel is fitted exactly
as in the serial loop. The progress bar is optional (needs ``tqdm``).
"""

import copy
import functools
from concurrent.futures import as_completed

import numpy as np
from numpy.lib.stride_tricks import as_strided

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from dipy.core.ndindex import ndindex
from dipy.reconst.quick_squash import quick_squash as _squash
from dipy.reconst.base import ReconstFit

from ._parallel import process_pool, resolve_n_jobs


def _progress_bar(total, verbose: bool):
    """Return a tqdm progress bar if available and requested."""
    if (not verbose) or (tqdm is None):
        return None
    return tqdm(total=int(total), position=0)


# Model attributes holding one entry per voxel (indexed by the voxel index);
# each worker receives only the entries of its own voxels.
_PER_VOXEL_ATTRS = ("_prior_sh",)

# Chunks per worker: enough to balance the load, few enough to keep the
# per-chunk overhead (pickling the model) small.
_CHUNKS_PER_JOB = 8


def _fit_chunk(model, method_name, data_rows):
    """Worker: fit voxels ``data_rows``; voxel ``i`` uses entry ``i`` of the
    model's per-voxel attributes."""
    single_voxel_fit = getattr(type(model), method_name).__wrapped__
    fits = [single_voxel_fit(model, row, i) for i, row in enumerate(data_rows)]
    for fit in fits:
        fit.model = None  # reattached in the main process; don't send it back
    return fits


def _fit_parallel(model, method_name, data, mask, n_jobs, bar):
    """Fit the voxels in ``mask`` with ``n_jobs`` worker processes."""
    voxels = np.argwhere(mask)
    fit_array = np.empty(data.shape[:-1], dtype=object)
    if len(voxels) == 0:
        return fit_array

    per_voxel = {name: getattr(model, name) for name in _PER_VOXEL_ATTRS
                 if getattr(model, name, None) is not None}
    base = copy.copy(model)
    for name in per_voxel:
        setattr(base, name, None)

    n_chunks = min(len(voxels), n_jobs * _CHUNKS_PER_JOB)
    chunks = np.array_split(voxels, n_chunks)
    with process_pool(n_jobs) as pool:
        futures = {}
        for chunk in chunks:
            idx = tuple(chunk.T)
            chunk_model = copy.copy(base)
            for name, values in per_voxel.items():
                setattr(chunk_model, name, values[idx])
            future = pool.submit(_fit_chunk, chunk_model, method_name, data[idx])
            futures[future] = chunk
        for future in as_completed(futures):
            chunk = futures[future]
            for ijk, fit in zip(chunk, future.result()):
                fit.model = model
                fit_array[tuple(ijk)] = fit
            if bar is not None:
                bar.update(len(chunk))
    return fit_array


def multi_voxel_fit_qp(single_voxel_fit_qp):
    """Turn a single-voxel fit into one that also accepts volumes.

    The wrapped method must have the signature
    ``fit(self, data_1d, ijk, verbose=False) -> fit_object``; ``ijk`` is the
    voxel index, or None when a single voxel is passed. The returned method
    takes ``(data, mask=None, verbose=False, n_jobs=1)``; with ``n_jobs`` other
    than 1, voxels are fitted in that many processes (``-1``: one per CPU).
    """
    @functools.wraps(single_voxel_fit_qp)
    def new_fit_qp(self, data, mask=None, verbose=False, n_jobs=1):
        # If only one voxel just return a normal fit
        if data.ndim == 1:
            return single_voxel_fit_qp(self, data, None, verbose=verbose)

        # Make a mask if mask is None
        if mask is None:
            shape = data.shape[:-1]
            strides = (0,) * len(shape)
            mask = as_strided(np.array(True), shape=shape, strides=strides)
        # Check the shape of the mask if mask is not None
        elif mask.shape != data.shape[:-1]:
            raise ValueError("mask and data shape do not match")

        # Fit data where mask is True
        bar = _progress_bar(np.sum(mask), verbose=verbose)
        n_jobs = resolve_n_jobs(n_jobs)

        if n_jobs > 1:
            fit_array = _fit_parallel(self, single_voxel_fit_qp.__name__, data,
                                      np.asarray(mask, dtype=bool), n_jobs, bar)
        else:
            fit_array = np.empty(data.shape[:-1], dtype=object)
            for ijk in ndindex(data.shape[:-1]):
                if mask[ijk]:
                    fit_array[ijk] = single_voxel_fit_qp(self, data[ijk], ijk, verbose=verbose)
                    if bar is not None:
                        bar.update()

        if bar is not None:
            bar.close()

        return MultiVoxelFit(self, fit_array, mask)

    return new_fit_qp


class MultiVoxelFit(ReconstFit):
    """Holds an array of fits and allows access to their attributes and methods."""
    def __init__(self, model, fit_array, mask):
        self.model = model
        self.fit_array = fit_array
        self.mask = mask

    @property
    def shape(self):
        return self.fit_array.shape

    def __getattr__(self, attr):
        result = CallableArray(self.fit_array.shape, dtype=object)
        for ijk in ndindex(result.shape):
            if self.mask[ijk]:
                result[ijk] = getattr(self.fit_array[ijk], attr)
        return _squash(result, self.mask)

    def __getitem__(self, index):
        item = self.fit_array[index]
        if isinstance(item, np.ndarray):
            return MultiVoxelFit(self.model, item, self.mask[index])
        else:
            return item

    def predict(self, *args, **kwargs):
        """
        Predict for the multi-voxel object using each single-object's prediction
        API, with S0 provided from an array.
        """
        S0 = kwargs.get("S0", np.ones(self.fit_array.shape))
        idx = ndindex(self.fit_array.shape)
        ijk = next(idx)

        def gimme_S0(S0_in, ijk_in):
            if isinstance(S0_in, np.ndarray):
                return S0_in[ijk_in]
            else:
                return S0_in

        kwargs["S0"] = gimme_S0(S0, ijk)

        # If we have a mask, we might have some Nones up front, skip those:
        while self.fit_array[ijk] is None:
            ijk = next(idx)

        if not hasattr(self.fit_array[ijk], "predict"):
            raise NotImplementedError("This model does not have prediction implemented yet")

        first_pred = self.fit_array[ijk].predict(*args, **kwargs)
        result = np.zeros(self.fit_array.shape + (first_pred.shape[-1],))
        result[ijk] = first_pred

        for ijk in idx:
            kwargs["S0"] = gimme_S0(S0, ijk)
            # If it's masked, we predict a 0:
            if self.fit_array[ijk] is None:
                result[ijk] *= 0
            else:
                result[ijk] = self.fit_array[ijk].predict(*args, **kwargs)

        return result


class CallableArray(np.ndarray):
    """An array which can be called like a function."""
    def __call__(self, *args, **kwargs):
        result = np.empty(self.shape, dtype=object)
        for ijk in ndindex(self.shape):
            item = self[ijk]
            if item is not None:
                result[ijk] = item(*args, **kwargs)
        return _squash(result)
