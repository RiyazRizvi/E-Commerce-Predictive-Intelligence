import warnings

import pytest

from src.features.dataset import build_tables


@pytest.fixture(scope="session")
def tables():
    """The full pipeline on the real raw files, built once per test session (about 10 s)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return build_tables()


@pytest.fixture(scope="session")
def frames(tables):
    return {k: tables[k] for k in ["features", "targets", "meta", "outcomes"]}
