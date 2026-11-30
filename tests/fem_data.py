"""Locate real MPT-Calculator sweeps. Set PRISM_MPT_CALCULATOR to a checkout."""
import os
from pathlib import Path

import pytest

ROOT = os.environ.get("PRISM_MPT_CALCULATOR") or str(
    Path(__file__).resolve().parents[2]/"MPT-Calculator")
AVAILABLE = (Path(ROOT)/"Tests"/"Validation_Standards").is_dir()
requires_fem = pytest.mark.skipif(not AVAILABLE, reason="no MPT-Calculator checkout")
