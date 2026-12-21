"""Model sidecar metadata and manifest integrity (no model is loaded or evaluated here)."""
import hashlib
import json
from pathlib import Path

import pytest

MODELS = Path(__file__).resolve().parents[1] / "models"
REQUIRED = ["metadata_schema_version", "model_id", "model_name", "model_version", "use_case", "task_type", "status", "production_ready",
            "approved_for_operational_decisions", "artifact", "algorithm", "input_contract", "output_contract", "training", "evaluation",
            "limitations", "environment", "provenance", "unknowns"]
manifest_path = MODELS / "manifest.json"
pytestmark = pytest.mark.skipif(not manifest_path.exists(), reason="models/manifest.json not present")


def _manifest():
    return json.loads(manifest_path.read_text())


def test_manifest_lists_four_experimental_models_with_sidecars():
    m = _manifest()
    assert {x["model_id"] for x in m["models"]} == {"delivery_duration", "late_delivery", "customer_dissatisfaction", "seller_segmentation"}
    for x in m["models"]:
        assert x["status"] == "experimental" and x["production_ready"] is False
        assert (MODELS / x["metadata"]).exists()


def test_sidecars_are_complete_and_consistent_with_the_manifest():
    for x in _manifest()["models"]:
        d = json.loads((MODELS / x["metadata"]).read_text())
        assert all(k in d for k in REQUIRED), [k for k in REQUIRED if k not in d]
        assert d["status"] == "experimental" and d["production_ready"] is False and d["approved_for_operational_decisions"] is False
        assert d["artifact"]["sha256"] == x["sha256"] and d["artifact"]["filename"] == x["artifact"]
        assert d["limitations"] and d["unknowns"]


def test_feature_contracts_have_names_and_types():
    for x in _manifest()["models"]:
        d = json.loads((MODELS / x["metadata"]).read_text())
        feats = d["input_contract"]["features"]
        assert len(feats) == d["input_contract"]["n_features"] > 0
        assert all({"name", "kind", "pandas_dtype"} <= set(f) for f in feats)


def test_thresholds_and_mapping_match_the_use_case():
    by = {x["model_id"]: json.loads((MODELS / x["metadata"]).read_text()) for x in _manifest()["models"]}
    assert by["late_delivery"]["output_contract"]["decision_threshold"] == 0.04
    assert by["customer_dissatisfaction"]["output_contract"]["decision_threshold"] == 0.13
    assert by["delivery_duration"]["output_contract"]["decision_threshold"] is None
    assert set(by["seller_segmentation"]["output_contract"]["cluster_mapping"]) == {"0", "1", "2"}
    assert "30" in by["seller_segmentation"]["input_contract"]["eligibility_requirement"]["rule"]


def test_binary_hashes_match_when_binaries_are_present():
    present = 0
    for x in _manifest()["models"]:
        p = MODELS / x["artifact"]
        if p.exists():
            present += 1
            assert hashlib.sha256(p.read_bytes()).hexdigest() == x["sha256"], f"{p.name} changed"
    if present == 0:
        pytest.skip("model binaries are not in this checkout (kept outside git)")
