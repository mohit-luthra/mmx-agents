"""One error type for the whole backend.

Every failure surfaces as {code, message, fix, detail} so the UI can render a
status card instead of crashing.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    NOT_FOUND = "NOT_FOUND"
    VALIDATION = "VALIDATION"
    CONTRACT_BLOCKED = "CONTRACT_BLOCKED"
    UNSUPPORTED_FILE = "UNSUPPORTED_FILE"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    APPROVAL_INVALID = "APPROVAL_INVALID"
    FIX_NOT_APPLICABLE = "FIX_NOT_APPLICABLE"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    LLM_BAD_OUTPUT = "LLM_BAD_OUTPUT"
    RUN_LOCKED = "RUN_LOCKED"
    INTERNAL = "INTERNAL"


_HTTP_STATUS = {
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.VALIDATION: 422,
    ErrorCode.CONTRACT_BLOCKED: 422,
    ErrorCode.UNSUPPORTED_FILE: 415,
    ErrorCode.APPROVAL_REQUIRED: 409,
    ErrorCode.APPROVAL_INVALID: 403,
    ErrorCode.FIX_NOT_APPLICABLE: 409,
    ErrorCode.LLM_UNAVAILABLE: 503,
    ErrorCode.LLM_BAD_OUTPUT: 502,
    ErrorCode.RUN_LOCKED: 423,
    ErrorCode.INTERNAL: 500,
}


class AppError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        fix: str = "",
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix
        self.detail = detail or {}

    @property
    def http_status(self) -> int:
        return _HTTP_STATUS.get(self.code, 500)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code.value, "message": self.message, "fix": self.fix, "detail": self.detail}
