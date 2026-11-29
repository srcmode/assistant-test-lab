"""Pin the working directory to the repository root.

Some tests load the shipped `datasets/` directory by relative path, which only
resolves when pytest is run from the repo root. Pytest does not chdir by default,
so running `pytest assistant-test-lab/tests` from a parent directory found no
datasets and failed. That is a test-harness assumption, not a product bug, but a
suite that fails depending on where you stand is a suite people stop trusting.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    yield
