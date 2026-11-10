"""Shared test setup: import excerpts from the parent dir; isolate the ledger."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import usage_ledger  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_ledger(tmp_path, monkeypatch):
    """Point the ledger at a throwaway directory for every test."""
    monkeypatch.setattr(usage_ledger, "DB_PATH", str(tmp_path / "usage.db"))
    monkeypatch.setattr(usage_ledger, "ERROR_LOG", str(tmp_path / "errors.log"))
    return tmp_path
