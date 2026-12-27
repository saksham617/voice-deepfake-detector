from .auth import router as auth_router
from .legacy import public_router
from .legacy import router as legacy_router
from .rest import router as rest_router
from .websocket import router as ws_router

__all__ = ["auth_router", "legacy_router", "public_router", "rest_router", "ws_router"]
