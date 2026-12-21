"""Offline/batch inference layer for the four experimental models (no feature serving, API or tracking yet).

    from src.inference import ModelLoader, Predictor, score_batch
    predictor = Predictor(ModelLoader())          # verifies SHA-256 before deserializing, caches in memory
    predictor.predict("late_delivery", X)         # X: frame of the 29 order-placement features, indexed by order_id
    score_batch(predictor, X)                     # the three supervised models, record ids preserved

All models are experimental and not approved for operational decisions (see models/*.metadata.json).
"""
from src.inference.batch import SUPERVISED_MODEL_IDS, score_batch
from src.inference.contracts import InputContract, ValidationReport, validate_features
from src.inference.errors import (ArtifactIntegrityError, EligibilityError, InferenceError, InvalidPredictionError, ModelNotFoundError,
                                  SchemaValidationError)
from src.inference.loader import DEFAULT_MODELS_DIR, ModelBundle, ModelLoader
from src.inference.predictor import Predictor

__all__ = ["ModelLoader", "ModelBundle", "Predictor", "score_batch", "SUPERVISED_MODEL_IDS", "InputContract", "ValidationReport",
           "validate_features", "DEFAULT_MODELS_DIR", "InferenceError", "ModelNotFoundError", "ArtifactIntegrityError",
           "SchemaValidationError", "EligibilityError", "InvalidPredictionError"]
