"""Maps domain errors to HTTP responses with a stable body: {"error": {"type", "message", "issues"}}."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.serialize import SafeJSONResponse
from src.features.serving import HistoryHorizonError, RawOrderError, UnknownReferenceError
from src.inference.errors import (ArtifactIntegrityError, EligibilityError, InferenceError, InvalidPredictionError, ModelNotFoundError,
                                  SchemaValidationError)

log = logging.getLogger("api")


class NotReadyError(Exception):
    pass


class ApiNotFound(Exception):
    pass


class PayloadTooLarge(Exception):
    pass


def _body(kind: str, message: str, issues=None) -> dict:
    return {"error": {"type": kind, "message": message, "issues": issues or []}}


def install_error_handlers(app: FastAPI) -> None:
    def handler(status: int, kind: str, with_issues: bool = True):
        async def h(request: Request, exc: Exception):
            issues = getattr(exc, "issues", None) if with_issues else None
            msg = str(exc).split("\n")[0] if issues else str(exc)
            return SafeJSONResponse(status_code=status, content=_body(kind, msg, issues))
        return h

    for exc, status, kind in [(RawOrderError, 422, "invalid_raw_order"), (UnknownReferenceError, 422, "unknown_reference"),
                              (HistoryHorizonError, 422, "outside_history_horizon"), (SchemaValidationError, 422, "invalid_features"),
                              (EligibilityError, 422, "seller_not_eligible"), (ModelNotFoundError, 404, "model_not_found"),
                              (ApiNotFound, 404, "not_found"), (PayloadTooLarge, 413, "payload_too_large"), (NotReadyError, 503, "not_ready"),
                              (InvalidPredictionError, 500, "invalid_prediction"), (ArtifactIntegrityError, 500, "artifact_integrity")]:
        app.add_exception_handler(exc, handler(status, kind))

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError):
        issues = [{"problem": e["msg"], "field": ".".join(str(x) for x in e["loc"] if x != "body"), "type": e["type"]} for e in exc.errors()]
        return SafeJSONResponse(status_code=422, content=_body("invalid_request", "request does not match the schema", issues))

    @app.exception_handler(InferenceError)
    async def inference(request: Request, exc: InferenceError):
        return SafeJSONResponse(status_code=422, content=_body("inference_error", str(exc)))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content=_body("internal_error", "unexpected server error"))
