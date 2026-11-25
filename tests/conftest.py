"""Shared fixtures. Tests needing large local files (pretrained weights, raw data, built dataset) are skipped
when those files are absent.

Run from the project root:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRETRAINED = ROOT / "checkpoints" / "labram-base.pth"
ORIGINAL_CODE = ROOT.parent / "Kod" / "LaBraM"          # the original thesis code, for equivalence tests


def need(path):
    return pytest.mark.skipif(not Path(path).exists(), reason=f"{path} not available")


@pytest.fixture(autouse=True)
def _cpu_and_seed():
    torch.manual_seed(0)
    yield
