"""Exceptions raised by the inference layer. Every one derives from InferenceError so callers can catch them together."""
from __future__ import annotations


class InferenceError(Exception):
    """Base class for all inference-layer errors."""


class ModelNotFoundError(InferenceError):
    """The model id is not listed in the manifest."""


class ArtifactIntegrityError(InferenceError):
    """An artifact or its metadata does not match the manifest (hash, id, threshold, mapping). Raised BEFORE deserialization
    whenever the hash differs."""


class SchemaValidationError(InferenceError):
    """The input frame violates the model's input contract. `issues` lists every problem found, not just the first."""

    def __init__(self, message: str, issues: list[dict] | None = None):
        super().__init__(message)
        self.issues = issues or []


class EligibilityError(InferenceError):
    """A seller is not eligible for segmentation (fewer delivered single-seller orders than required)."""


class InvalidPredictionError(InferenceError):
    """A model produced an output that is not a valid prediction (non-finite value, probability outside [0, 1], unknown cluster)."""
