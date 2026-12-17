# Quick Start

This guide covers the basic workflow for fitting qMRI models.

## T2 mapping from PyPI

This walkthrough requires a release newer than 2.0.0. If the installed CLI
does not list `demo-t2` in `qmrpy --help`, use a newer wheel. No scanner data
or source checkout is needed.

```bash
python -m pip install --upgrade "qmrpy[io]"
qmrpy demo-t2 --out-dir t2-demo
qmrpy fit t2-mono --input t2-demo/echoes.nii.gz --output t2-demo/t2_fit_ms.nii.gz --te-ms 10,20,40,80
qmrpy validate --suite core --out-dir t2-demo/validation
```

The input is a 4 × 4 × 4 image with four echoes on the last axis, in matching
TE order. Each slab along the first axis has a known T2 of 40, 60, 80, or 100 ms.
Check both the fitted values and the image geometry:

```python
import nibabel as nib
import numpy as np

fitted = nib.load("t2-demo/t2_fit_ms.nii.gz")
truth = nib.load("t2-demo/t2_truth_ms.nii.gz")
np.testing.assert_allclose(fitted.get_fdata(), truth.get_fdata(), rtol=0, atol=0.001)
np.testing.assert_array_equal(fitted.affine, truth.affine)
print("T2 values and image geometry match.")
```

This noise-free example checks the workflow, not accuracy on measured images.
The core validation report is in `t2-demo/validation/summary.md`.

## Basic Workflow

All models follow a consistent pattern:

1. Create a model with acquisition parameters
2. Call `fit()` for single voxel or `fit_image()` for volumes

## Example: Mono-exponential T2

```python
import numpy as np
from qmrpy.models.t2 import T2Mono

# Echo times in milliseconds
te_ms = np.array([10, 20, 30, 40, 50])

# Create model
model = T2Mono(te_ms=te_ms)

# Single voxel fit
signal = np.array([100, 80, 64, 51, 41])
result = model.fit(signal)
print(f"T2 = {result['t2_ms']:.1f} ms, M0 = {result['m0']:.1f}")
```

## Image Fitting

For multi-dimensional data, use `fit_image()`:

```python
# 3D volume with echoes as last dimension
volume = np.random.rand(64, 64, 10, 5) * 100  # (x, y, z, n_echoes)

# Fit with automatic Otsu masking
maps = model.fit_image(volume, mask="otsu")
t2_map = maps["t2_ms"]  # Shape: (64, 64, 10)
# 追加情報は maps.quality / maps.diagnostics で参照可能
```

## Parallel Processing

Enable parallel fitting with `n_jobs`:

```python
# Use all CPU cores
maps = model.fit_image(volume, mask="otsu", n_jobs=-1)
```

## Progress Bar

Show progress during fitting:

```python
import logging
logging.basicConfig(level=logging.INFO)

maps = model.fit_image(volume, mask="otsu", n_jobs=-1, verbose=True)
# Output: T2Mono: 4096 voxels, n_jobs=-1, shape=(64, 64, 10)
#         T2Mono: 100%|██████| 4096/4096 [00:05<00:00, 800voxel/s]
```

## Functional API

For quick one-off fits:

```python
from qmrpy import fit_t2_mono

result = fit_t2_mono(signal, te_ms=te_ms)
```

## Next Steps

- [T1 Mapping Guide](../guide/t1-mapping.md)
- [T2 Mapping Guide](../guide/t2-mapping.md)
- [API Reference](../api/index.md)
