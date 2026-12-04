"""Composable FastAPI control-plane application assembly."""

import threading
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any

from modoforge_runtime_protocol.server import (
    AUTHORIZATION_HEADER, FAILED, HEALTH_PATH, MODEL_PATH, READY, SHUTDOWN_PATH, SHUTTING_DOWN,
    STOPPING, bearer_authorization,
)

from .errors import RuntimeServerError, UnauthorizedError, error_payload
from .lifecycle import ServerLifecycle
from .state import ServerStateStore


def create_runtime_app(
    *,
    title: str,
    model_info: Mapping[str, Any] | Any,
    state_store: ServerStateStore,
    lifecycle: ServerLifecycle,
    auth_token: str | None = None,
    routers: tuple[Any, ...] = (),
    preserve_validation_errors: bool = False,
    shutdown_thread_factory: Any = threading.Thread,
    track_requests: bool = True,
    mark_stopping_on_lifespan_exit: bool = True,
) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    def current_model_info() -> dict[str, Any]:
        value = model_info() if callable(model_info) else model_info
        return dict(value)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state_store.write(status=READY)
        try:
            yield
        except BaseException:
            state_store.write(status=FAILED)
            raise
        finally:
            if mark_stopping_on_lifespan_exit:
                state_store.write(status=STOPPING)
            await lifecycle.close()

    app = FastAPI(title=title, version="1.0", lifespan=lifespan)

    @app.exception_handler(RuntimeServerError)
    async def runtime_error_handler(_request: Request, exc: RuntimeServerError):
        return JSONResponse(error_payload(exc), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def exception_handler(_request: Request, exc: Exception):
        return JSONResponse(error_payload(exc), status_code=500)

    if not preserve_validation_errors:
        @app.exception_handler(RequestValidationError)
        async def validation_error_handler(
            _request: Request,
            exc: RequestValidationError,
        ):
            error = RuntimeServerError(
                "request validation failed",
                status_code=422,
                code="validation_error",
                error_type="RequestValidationError",
                details={"errors": jsonable_encoder(exc.errors())},
            )
            return JSONResponse(error_payload(error), status_code=422)

    @app.middleware("http")
    async def runtime_middleware(request: Request, call_next):
        if auth_token and request.headers.get(AUTHORIZATION_HEADER) != bearer_authorization(auth_token):
            return JSONResponse(
                error_payload(UnauthorizedError("invalid bearer token")),
                status_code=401,
            )
        if not lifecycle.accepting_requests and request.url.path != HEALTH_PATH:
            error = RuntimeServerError(
                "runtime server is stopping",
                status_code=503,
                code="server_stopping",
                error_type="RuntimeServerUnavailable",
            )
            return JSONResponse(error_payload(error), status_code=503)
        if track_requests:
            state_store.touch_request()
        return await call_next(request)

    @app.get(HEALTH_PATH)
    async def health() -> dict[str, Any]:
        return {"status": state_store.snapshot()["status"], **current_model_info()}

    @app.get(MODEL_PATH)
    async def runtime_model() -> dict[str, Any]:
        return current_model_info()

    @app.post(SHUTDOWN_PATH)
    async def shutdown(request: Request) -> dict[str, str]:
        await lifecycle.begin_shutdown()
        state_store.write(status=STOPPING)

        callback = getattr(
            request.app.state,
            "runtime_shutdown_callback",
            None,
        )

        def request_server_exit() -> None:
            if callback is not None:
                callback()

        shutdown_thread_factory(target=request_server_exit, daemon=True).start()
        return {"status": SHUTTING_DOWN}

    for router in routers:
        app.include_router(router)
    return app


__all__ = ["create_runtime_app"]
