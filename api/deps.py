from __future__ import annotations

from fastapi import Request

from api.errors import NotReadyError
from api.state import AppState


def get_state(request: Request) -> AppState:
    st = getattr(request.app.state, "app_state", None)
    if st is None or not st.ready:
        raise NotReadyError("the application is still loading models and reference data")
    return st
