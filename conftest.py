"""Pytest configuration — adds project root to path so `from src...` works."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def empirical_audit_path():
    from src.ml.data import DEFAULT_AUDIT_PATH

    fixture = Path("tests/fixtures/synthetic_audit.csv").resolve()
    if not DEFAULT_AUDIT_PATH.is_file() or DEFAULT_AUDIT_PATH.resolve() == fixture:
        pytest.skip("Requires the authorised empirical audit corpus")
    return DEFAULT_AUDIT_PATH
