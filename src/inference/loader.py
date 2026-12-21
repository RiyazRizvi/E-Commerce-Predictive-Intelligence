"""Trusted artifact loading: manifest lookup, SHA-256 verification BEFORE deserialization, metadata cross-checks, in-memory cache.

Trust model. `models/manifest.json` (tracked in git) is the trust anchor: a joblib/pickle file is deserialized only if the bytes
that were hashed are the bytes that are loaded and the hash equals the manifest value. Anyone who can edit both the manifest and
the binary can defeat this check, so only use it for artifacts produced in this project. Loading never trains, tunes or rewrites
anything; the model binaries are opened read-only.
"""
from __future__ import annotations

import hashlib
import io
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.data.loading import PROJECT_ROOT
from src.features.seller_profile import SEGMENTATION_MIN_DELIVERED
from src.inference.contracts import InputContract
from src.inference.errors import ArtifactIntegrityError, ModelNotFoundError

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
TASK_REGRESSION, TASK_CLASSIFICATION, TASK_CLUSTERING = "regression", "binary_classification", "clustering_unsupervised"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ModelBundle:
    """Everything the predictor needs for one model; built once and cached by the loader."""
    model_id: str
    task_type: str
    pipeline: Any
    metadata: dict
    manifest_entry: dict
    contract: InputContract
    sha256: str
    threshold: float | None = None                 # classification only (from the artifact, equal to the sidecar value)
    cluster_names: dict[int, str] | None = None    # clustering only (from the artifact, equal to the sidecar mapping)
    min_delivered_orders: int | None = None        # clustering only (eligibility requirement)
    categorical_levels: dict[str, tuple] = field(default_factory=dict)   # levels seen by the fitted one-hot encoder (informational)

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    @property
    def production_ready(self) -> bool:
        return bool(self.metadata["production_ready"])


def _categorical_levels(pipeline) -> dict[str, tuple]:
    """Levels learned by the fitted one-hot encoder, per input column (used only to REPORT unseen categories)."""
    levels: dict[str, tuple] = {}
    try:
        ct = pipeline.steps[0][1]
        for name, transformer, cols in ct.transformers_:
            step = getattr(transformer, "named_steps", {}).get("onehot")
            if step is not None:
                for col, cats in zip(cols, step.categories_):
                    levels[col] = tuple(cats)
    except Exception:          # informational only: never block inference because of it
        return {}
    return levels


class ModelLoader:
    """Loads the models listed in the manifest, verifies them, and keeps loaded bundles in memory."""

    def __init__(self, models_dir: Path | str = DEFAULT_MODELS_DIR, manifest_name: str = "manifest.json"):
        self.models_dir = Path(models_dir)
        manifest_path = self.models_dir / manifest_name
        if not manifest_path.is_file():
            raise ArtifactIntegrityError(f"manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        self.registry: dict[str, dict] = {e["model_id"]: e for e in self.manifest["models"]}
        self._cache: dict[str, ModelBundle] = {}
        self._lock = threading.Lock()
        self.load_count = 0            # number of real deserializations (cache misses); used by tests and diagnostics

    # ------------------------------------------------------------------ introspection
    @property
    def model_ids(self) -> list[str]:
        return sorted(self.registry)

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._cache

    def cache_info(self) -> dict:
        return {"loaded": sorted(self._cache), "deserializations": self.load_count}

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    # ------------------------------------------------------------------ verification
    def _entry(self, model_id: str) -> dict:
        try:
            return self.registry[model_id]
        except KeyError:
            raise ModelNotFoundError(f"unknown model_id {model_id!r}; available: {self.model_ids}") from None

    def _artifact_path(self, entry: dict) -> Path:
        name = entry["artifact"]
        if Path(name).name != name:
            raise ArtifactIntegrityError(f"manifest artifact name must be a plain file name, got {name!r}")
        return self.models_dir / name

    def _read_verified(self, model_id: str) -> tuple[bytes, dict]:
        """Read the artifact bytes once and verify their SHA-256 against the manifest. Returns (bytes, entry)."""
        entry = self._entry(model_id)
        path = self._artifact_path(entry)
        if not path.is_file():
            raise ArtifactIntegrityError(f"artifact file missing for {model_id}: {path.name}")
        data = path.read_bytes()
        actual = sha256_bytes(data)
        if actual != entry["sha256"]:
            raise ArtifactIntegrityError(f"integrity verification failed for {model_id}: expected {entry['sha256'][:12]}..., got {actual[:12]}...")
        return data, entry

    def verify(self, model_id: str) -> bool:
        """Hash-check one artifact without deserializing it. Raises ArtifactIntegrityError on any mismatch."""
        self._read_verified(model_id)
        return True

    def verify_all(self) -> dict[str, bool]:
        return {m: self.verify(m) for m in self.model_ids}

    # ------------------------------------------------------------------ loading
    def load(self, model_id: str) -> ModelBundle:
        """Return the verified, cached bundle for `model_id` (deserializes at most once per loader)."""
        with self._lock:
            if model_id in self._cache:
                return self._cache[model_id]
            data, entry = self._read_verified(model_id)             # hash check happens BEFORE joblib.load
            artifact = joblib.load(io.BytesIO(data))
            bundle = self._build_bundle(model_id, entry, artifact, sha256_bytes(data))
            self._cache[model_id] = bundle
            self.load_count += 1
            return bundle

    def _build_bundle(self, model_id: str, entry: dict, artifact: Any, digest: str) -> ModelBundle:
        meta_path = self.models_dir / entry["metadata"]
        if Path(entry["metadata"]).name != entry["metadata"] or not meta_path.is_file():
            raise ArtifactIntegrityError(f"metadata file missing or invalid for {model_id}: {entry['metadata']}")
        metadata = json.loads(meta_path.read_text())
        if metadata.get("model_id") != model_id or metadata["artifact"]["sha256"] != entry["sha256"]:
            raise ArtifactIntegrityError(f"sidecar metadata disagrees with the manifest for {model_id}")

        is_dict = isinstance(artifact, dict)
        pipeline = (artifact.get("model") or artifact.get("pipeline")) if is_dict else artifact
        if pipeline is None or not hasattr(pipeline, "feature_names_in_"):
            raise ArtifactIntegrityError(f"{model_id}: artifact does not contain a fitted pipeline with feature names")
        task = metadata["task_type"]
        if task not in (TASK_REGRESSION, TASK_CLASSIFICATION, TASK_CLUSTERING):
            raise ArtifactIntegrityError(f"{model_id}: unsupported task_type {task!r}")

        contract = InputContract.from_metadata(model_id, metadata)
        if list(pipeline.feature_names_in_) != list(contract.feature_names):
            raise ArtifactIntegrityError(f"{model_id}: sidecar feature list differs from the fitted pipeline's feature_names_in_")

        threshold = cluster_names = min_orders = None
        if task == TASK_CLASSIFICATION:
            threshold = float(artifact["threshold"])
            if threshold != float(metadata["output_contract"]["decision_threshold"]):
                raise ArtifactIntegrityError(f"{model_id}: threshold in the artifact ({threshold}) differs from the sidecar")
            if list(artifact["feature_names"]) != list(contract.feature_names):
                raise ArtifactIntegrityError(f"{model_id}: artifact feature_names differ from the sidecar")
        elif task == TASK_CLUSTERING:
            cluster_names = {int(k): v for k, v in artifact["cluster_names"].items()}
            if cluster_names != {int(k): v for k, v in metadata["output_contract"]["cluster_mapping"].items()}:
                raise ArtifactIntegrityError(f"{model_id}: cluster mapping in the artifact differs from the sidecar")
            min_orders = int(artifact["min_delivered_orders"])
            if min_orders != SEGMENTATION_MIN_DELIVERED:
                raise ArtifactIntegrityError(f"{model_id}: eligibility requirement {min_orders} differs from the project constant {SEGMENTATION_MIN_DELIVERED}")
            if list(artifact["features"]) != list(contract.feature_names):
                raise ArtifactIntegrityError(f"{model_id}: artifact features differ from the sidecar")
        elif task == TASK_REGRESSION and is_dict:
            raise ArtifactIntegrityError(f"{model_id}: expected a bare pipeline for regression")
        return ModelBundle(model_id=model_id, task_type=task, pipeline=pipeline, metadata=metadata, manifest_entry=entry, contract=contract,
                           sha256=digest, threshold=threshold, cluster_names=cluster_names, min_delivered_orders=min_orders,
                           categorical_levels=_categorical_levels(pipeline))
