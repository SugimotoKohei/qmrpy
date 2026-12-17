"""Small independently generated synthetic example for the T2 quickstart."""

from __future__ import annotations

from pathlib import Path


def write_t2_example(out_dir: Path) -> tuple[Path, Path]:
    """Write an echo-last NIfTI and its ground-truth T2 map in milliseconds."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError('NIfTI support requires pip install "qmrpy[io]"') from exc

    import numpy as np

    echoes_path = out_dir / "echoes.nii.gz"
    truth_path = out_dir / "t2_truth_ms.nii.gz"
    for path in (echoes_path, truth_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists; choose a new output directory")

    te_ms = np.array([10.0, 20.0, 40.0, 80.0])
    truth = np.broadcast_to(np.array([40, 60, 80, 100])[:, None, None], (4, 4, 4))
    affine = np.array([[2, 0, 0, -11], [0, 2, 0, -13], [0, 0, 3, 9], [0, 0, 0, 1]])
    # Construct directly from the analytical signal, not the implementation under test.
    signal = 1000 * np.exp(-te_ms / truth[..., None])
    out_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(signal.astype(np.float32), affine), echoes_path)
    nib.save(nib.Nifti1Image(truth.astype(np.float32), affine), truth_path)
    return echoes_path, truth_path
