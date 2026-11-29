"""Pytest configuration ensuring the engine package is importable."""

import sys
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = Path(__file__).resolve().parent

for entry in (str(ENGINE_ROOT), str(TESTS_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
