"""Bound multipart intake before it reaches the scan store."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from starlette.datastructures import FormData, Headers, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect, Request

from trenchtwin.georef import MAX_CONTROL_POINTS_BYTES
from trenchtwin.io import READ_SUFFIXES

_MAX_METADATA_BYTES = 64 * 1024
_MAX_PART_HEADER_BYTES = 16 * 1024
_BODY_ALLOWANCE_BYTES = 1024 * 1024


class UploadProblem(MultiPartException):
    def __init__(self, code: str, message: str, status: int) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class _ScanForm(MultiPartParser):
    """Apply file and metadata limits to the parser callbacks, before spooling."""

    def __init__(
        self, headers: Headers, body: AsyncGenerator[bytes, None], max_file_bytes: int
    ) -> None:
        super().__init__(headers, body, max_files=2, max_fields=6)
        self.max_file_bytes = max_file_bytes
        self.files: list[UploadFile] = []
        self.part_bytes = 0
        self.header_bytes = 0
        self.complete = False

    def on_part_begin(self) -> None:
        super().on_part_begin()
        self.part_bytes = 0
        self.header_bytes = 0

    def _count_header(self, size: int) -> None:
        self.header_bytes += size
        if self.header_bytes > _MAX_PART_HEADER_BYTES:
            raise UploadProblem("upload_too_large", "Multipart headers exceed 16 KB per part.", 413)

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._count_header(end - start)
        super().on_header_field(data, start, end)

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._count_header(end - start)
        super().on_header_value(data, start, end)

    def on_headers_finished(self) -> None:
        super().on_headers_finished()
        part = self._current_part
        if part.file is not None:
            self.files.append(part.file)
        if part.field_name == "file" and part.file is not None:
            suffix = Path(part.file.filename or "").suffix.lower()
            if suffix not in READ_SUFFIXES:
                raise UploadProblem(
                    "unsupported_format",
                    f"Format '{suffix}' is not supported. Use one of: {', '.join(READ_SUFFIXES)}.",
                    415,
                )

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        self.part_bytes += end - start
        field = self._current_part.field_name
        if field == "file" and self._current_part.file is not None:
            if self.part_bytes > self.max_file_bytes:
                raise UploadProblem("upload_too_large", "Scan file exceeds the upload limit.", 413)
        elif field == "control_points":
            if self.part_bytes > MAX_CONTROL_POINTS_BYTES:
                raise UploadProblem("invalid_control_points", "Control points exceed 64 KB.", 413)
        elif self.part_bytes > _MAX_METADATA_BYTES:
            raise UploadProblem("upload_too_large", "Form metadata exceeds 64 KB per field.", 413)
        super().on_part_data(data, start, end)

    def on_end(self) -> None:
        self.complete = True


@asynccontextmanager
async def scan_form(request: Request, max_file_bytes: int) -> AsyncIterator[FormData]:
    """Read a bounded multipart request and close spooled files on every exit path."""
    content_type = request.headers.get("content-type", "")
    if content_type.split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise UploadProblem("bad_request", "Field 'file' is required.", 400)

    max_body_bytes = max_file_bytes + _BODY_ALLOWANCE_BYTES

    async def body() -> AsyncGenerator[bytes, None]:
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > max_body_bytes:
                raise UploadProblem(
                    "upload_too_large", "Multipart body exceeds the upload limit.", 413
                )
            yield chunk

    parser = _ScanForm(request.headers, body(), max_file_bytes)
    try:
        try:
            length = request.headers.get("content-length")
            if length is not None and int(length) > max_body_bytes:
                raise UploadProblem(
                    "upload_too_large", "Multipart body exceeds the upload limit.", 413
                )
            form = await parser.parse()
            if not parser.complete:
                raise UploadProblem("bad_request", "Incomplete multipart upload.", 400)
        except UploadProblem:
            raise
        except (ClientDisconnect, MultiPartException, ValueError) as exc:
            raise UploadProblem("bad_request", "Invalid multipart upload.", 400) from exc
        yield form
    finally:
        for file in parser.files:
            file.file.close()
