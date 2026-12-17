#!/usr/bin/env python3
"""Run validation with the historical repository-relative defaults."""

from pathlib import Path

from qmrpy._validation import main as _main


def main(argv: list[str] | None = None) -> int:
    return _main(argv, source_root=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    raise SystemExit(main())
