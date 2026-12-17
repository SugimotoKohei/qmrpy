"""Exercise the installed console script from outside the checkout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np


def main() -> None:
    cli = Path(sys.executable).parent / ("qmrpy.exe" if os.name == "nt" else "qmrpy")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for args in (
            ["info"],
            ["demo-t2", "--out-dir", "demo"],
            [
                "fit",
                "t2-mono",
                "--input",
                "demo/echoes.nii.gz",
                "--output",
                "demo/t2_fit_ms.nii.gz",
                "--te-ms",
                "10,20,40,80",
            ],
            ["validate", "--suite", "core", "--out-dir", "validation"],
            ["validate", "--suite", "decaes", "--out-dir", "parity"],
        ):
            subprocess.run([str(cli), *args], cwd=work, env=env, check=True)

        fitted = nib.load(work / "demo/t2_fit_ms.nii.gz")
        truth = nib.load(work / "demo/t2_truth_ms.nii.gz")
        assert fitted.shape == truth.shape == (4, 4, 4)
        np.testing.assert_allclose(fitted.get_fdata(), truth.get_fdata(), rtol=0, atol=0.001)
        np.testing.assert_array_equal(fitted.affine, truth.affine)

        summary = json.loads((work / "validation/summary.json").read_text(encoding="utf-8"))
        core = summary["suites"]["core"]
        assert core["n_cases"] == core["n_pass"] > 0 and core["n_fail"] == 0, core
        parity = json.loads((work / "parity/summary.json").read_text(encoding="utf-8"))
        assert parity["suites"]["decaes"]["n_cases"] == 5, parity

        print(f"T2 values and affine verified; {core['n_pass']} core cases passed.")
        print("DECAES reports generated for 5 reference cases.")


if __name__ == "__main__":
    main()
