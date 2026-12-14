"""FastAPI application factory. Routers are discovered, not listed."""

from __future__ import annotations

import importlib
import pkgutil

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from mmx import __version__
from mmx.core.config import get_settings
from mmx.core.errors import AppError, ErrorCode
from mmx.core.logging import configure_logging, get_logger

log = get_logger("mmx")


def _include_routers(app: FastAPI) -> None:
    import mmx.api.routers as pkg

    for mod in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{pkg.__name__}.{mod.name}")
        if hasattr(module, "router"):
            app.include_router(module.router)


def create_app() -> FastAPI:
    s = get_settings()
    configure_logging(s.log_level)
    app = FastAPI(title=s.app_name, version=__version__,
                  description="Agent-assisted Media ROI / MMX platform. Deterministic core, bounded agents, human approval for meaning-changing actions.")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content=AppError(ErrorCode.VALIDATION, "Request is not valid", fix="Check the inputs.",
                                                              detail={"errors": exc.errors()[:5]}).to_dict())

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return JSONResponse(status_code=500, content=AppError(ErrorCode.INTERNAL, "Something went wrong on the server",
                                                              fix="Retry; if it persists, check the backend log.",
                                                              detail={"type": type(exc).__name__}).to_dict())

    _include_routers(app)
    return app


app = create_app()
