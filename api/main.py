"""FastAPI application: `uvicorn api.main:app`. Models and reference data are loaded ONCE in the lifespan hook.

Docs: /docs (Swagger UI) and /redoc. Liveness: /health. Readiness: /ready (503 until startup finished).
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.config import Settings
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


def create_app(settings: Settings | None = None, *, preload: bool = True) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.app_state = None
        if preload:
            log.info("loading models and reference data ...")
            app.state.app_state = load_state(settings)
            log.info("ready: %s", app.state.app_state.load_seconds)
        yield

    app = FastAPI(title="E-Commerce Predictive Intelligence API", version="0.4.0", description=DESCRIPTION, lifespan=lifespan,
                  default_response_class=SafeJSONResponse)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"], allow_headers=["*"])
    install_error_handlers(app)
    for r in (system.router, orders.router, sellers.router, models.router, monitoring.router, registry.router):
        app.include_router(r)
    return app


app = create_app()
