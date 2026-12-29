"""HTTP plumbing shared by the servers for this computer: `memkernel serve` and `memkernel ui`."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from typing import Any, Optional

MAX_BODY = 1024 * 1024


class ServiceError(Exception):
    """A request that is refused with the HTTP status *status* and *message* as the reason."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class LocalHandler(BaseHTTPRequestHandler):
    """A request handler that logs nothing, names no Python version and reads only bounded JSON bodies."""

    timeout = 15
    server_version = "memkernel"
    sys_version = ""

    def log_message(self, fmt, *args):
        pass

    def send_bytes(self, status: int, data: bytes, content_type: str, headers: Optional[dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status: int, obj: Any) -> None:
        self.send_bytes(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def read_json(self) -> dict[str, Any]:
        """Returns the JSON object in the body. Raises `ServiceError` for anything else.

        A web page of another site cannot send application/json without asking first, which no server here allows.
        """
        if self.headers.get_content_type() != "application/json":
            raise ServiceError(415, "Content-Type must be application/json")
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            raise ServiceError(411, "Content-Length is required")
        if int(length) > MAX_BODY:
            raise ServiceError(413, f"body is larger than {MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(int(length)).decode("utf-8"))
        except (ValueError, RecursionError):
            raise ServiceError(400, "body is not valid JSON") from None
        if not isinstance(body, dict):
            raise ServiceError(400, "body must be a JSON object")
        return body
