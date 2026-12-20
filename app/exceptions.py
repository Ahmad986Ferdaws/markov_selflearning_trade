"""The one exception type the web surface turns into a JSON error body."""

from fastapi import Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """A client-facing error: ``message`` becomes ``{"detail": message}`` with
    ``status_code`` (default 400)."""

    def __init__(self, message: str, status_code: int = 400):
        # Pass the message up so str(exc), tracebacks, and log lines show it
        # (previously they showed an empty string).
        super().__init__(message)
        self.message = message
        self.status_code = status_code


async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's own 422 body, unless it cannot be encoded.

    The default handler echoes the offending ``input``. JSONResponse refuses
    NaN and Infinity ("Out of range float values") and cannot encode a lone
    surrogate (UnicodeEncodeError); both are ValueErrors and were a 500. Then
    the entries keep only loc, msg and type, the keys HTTPValidationError
    requires.
    """
    try:
        return await request_validation_exception_handler(request, exc)
    except ValueError:
        detail = [{"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
                  for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})
