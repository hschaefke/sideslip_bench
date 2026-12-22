"""Shared by the self-checks: tests on the real data are skipped, never downloaded, when it is missing."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sideslip_bench.data import DATA_DIR, SPLITS  # noqa: E402


@pytest.fixture
def real_data() -> Path:
    if not all(any((DATA_DIR / s).glob("*.h5")) for s in SPLITS):
        pytest.skip("no data/revsted (run ssb.load once)")
    return DATA_DIR
