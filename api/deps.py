from __future__ import annotations

import threading

from fastapi import Request

from api.errors import NotReadyError
from api.state import AppState

_lock = threading.Lock()


def ensure_state(app) -> AppState | None:
    """Return the loaded state; in snapshot mode load it on first use (serverless runtimes may not run lifespan start-up). Safe under concurrency."""
    st = getattr(app.state, "app_state", None)
    if st is not None and st.ready:
        return st
    loader = getattr(app.state, "lazy_loader", None)
    if loader is None:
        return None
    with _lock:
        st = getattr(app.state, "app_state", None)
        if st is None or not st.ready:
            app.state.app_state = loader()
        return app.state.app_state


def get_state(request: Request) -> AppState:
    st = ensure_state(request.app)
    if st is None or not st.ready:
        raise NotReadyError("the application is still loading models and reference data")
    return st
