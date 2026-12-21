"""Public-serving safeguards: a small per-client rate limiter and CDN cache headers for read-only responses.

Honest scope: the limiter is PER SERVER INSTANCE (serverless instances do not share memory) and is a backstop. The real protection is the
platform WAF rate-limit rule plus the CDN cache (cache hits never reach this code). CORS is NOT a security boundary and is not relied on.
"""
from __future__ import annotations

import time

from fastapi import FastAPI, Request

from api.config import Settings
from api.serialize import SafeJSONResponse

EXEMPT = ("/health", "/ready")
MAX_KEYS = 5000


def install_public_guards(app: FastAPI, settings: Settings) -> None:
    limit = settings.rate_limit_per_minute
    cache = settings.public_cache_seconds
    windows: dict[tuple[str, int], int] = {}

    if limit > 0:
        @app.middleware("http")
        async def rate_limit(request: Request, call_next):
            if request.url.path in EXEMPT:
                return await call_next(request)
            fwd = request.headers.get("x-forwarded-for", "")
            client = (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")) or "unknown"
            now = int(time.time())
            window = now // 60
            if len(windows) > MAX_KEYS:
                windows.clear()
            key = (client, window)
            cost = 3 if request.method == "POST" else 1          # predictions are the expensive calls
            windows[key] = windows.get(key, 0) + cost
            if windows[key] > limit:
                retry = 60 - (now % 60)
                return SafeJSONResponse(status_code=429, headers={"Retry-After": str(retry)}, content={"error": {
                    "type": "rate_limited", "message": f"Too many requests. Please wait {retry} seconds and try again.", "issues": []}})
            return await call_next(request)

    if cache > 0:
        @app.middleware("http")
        async def cdn_cache(request: Request, call_next):
            response = await call_next(request)
            if request.method == "GET" and response.status_code == 200 and request.url.path.startswith("/api/v1/"):
                response.headers["Cache-Control"] = f"public, max-age=0, s-maxage={cache}, stale-while-revalidate={cache}"
            return response
