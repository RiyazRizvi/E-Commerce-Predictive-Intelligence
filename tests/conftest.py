import warnings

import pytest

from src.data.loading import RAW_DIR
from src.features.dataset import build_tables


@pytest.fixture(scope="session")
def tables():
    """The full pipeline on the real raw files, built once per test session (about 10 s). Skipped when the raw CSVs are not present
    (they are kept outside git, so a fresh clone / CI run has none)."""
    if not (RAW_DIR / "olist_orders_dataset.csv").exists():
        pytest.skip("data/raw is not available (kept outside git)")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return build_tables()


@pytest.fixture(scope="session")
def frames(tables):
    return {k: tables[k] for k in ["features", "targets", "meta", "outcomes"]}
