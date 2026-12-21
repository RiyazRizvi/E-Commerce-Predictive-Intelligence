"""FastAPI application: `uvicorn api.main:app`. Models and reference data are loaded ONCE in the lifespan hook.

Docs: /docs (Swagger UI) and /redoc. Liveness: /health. Readiness: /ready (503 until startup finished).
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import dataclasses
import json

from api.config import Settings
from api.protect import install_public_guards
from api.errors import install_error_handlers
from api.routers import models, monitoring, orders, registry, sellers, system
from api.serialize import SafeJSONResponse
from api.state import load_state

log = logging.getLogger("api")
DESCRIPTION = """Historical-replay API for the E-Commerce Predictive Intelligence project.

**All models are experimental (`production_ready = false`).** Predictions are not production-approved decisions.
The late-delivery model performed below baseline on the reserved test window; the dissatisfaction model is modest and carries the
D-65 review-history look-ahead; seller segmentation has weak separation. Data are the public Olist dataset, development window only.
"""


def effective_settings(settings: Settings) -> Settings:
    """Snapshot (public) mode applies the snapshot's public-serving defaults unless an environment variable overrides them."""
    if settings.runtime_dir is not None and (settings.runtime_dir / "manifest.json").exists():
        defaults = json.loads((settings.runtime_dir / "manifest.json").read_text()).get("public_defaults", {})
        changes = {k: v for k, v in defaults.items() if k.upper() not in settings.explicit_env and hasattr(settings, k)}
        return dataclasses.replace(settings, **changes)
    return settings


def create_app(settings: Settings | None = None, *, preload: bool = True) -> FastAPI:
    settings = effective_settings(settings or Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "app_state", None) is None:
            app.state.app_state = None
        if preload and app.state.app_state is None:
            log.info("loading models and reference data ...")
            app.state.app_state = load_state(settings)
            log.info("ready: %s", app.state.app_state.load_seconds)
        yield

    app = FastAPI(title="E-Commerce Predictive Intelligence API", version="0.4.0", description=DESCRIPTION, lifespan=lifespan,
                  default_response_class=SafeJSONResponse)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"], allow_headers=["*"])
    app.state.lazy_loader = (lambda: load_state(settings)) if settings.runtime_dir is not None else None
    install_error_handlers(app)
    install_public_guards(app, settings)
    for r in (system.router, orders.router, sellers.router, models.router, monitoring.router, registry.router):
        app.include_router(r)
    return app


app = create_app()
