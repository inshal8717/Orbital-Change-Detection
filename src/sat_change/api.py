"""HTTP service for the change head: a thin layer over ``detect.run_detection``.

Run:  SAT_CHECKPOINT=outputs/release/head_ssl4eo_seed44.pt python -m uvicorn --factory sat_change.api:create_app

Endpoints: GET /health, GET /model, POST /detect (two files, ``output`` = summary, mask or score). Settings come from
environment variables (see ``Settings``); docs/research/FASTAPI_PLAN.md has the reasons for each choice.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import logging
import os
import tempfile
import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from PIL import Image

from sat_change.data.io import image_shape
from sat_change.detect import run_detection
from sat_change.models.checkpoint import load_detector
from sat_change.models.head import SiameseChange
from sat_change.models.pretrained import SSL4EO_BANDS

log = logging.getLogger("sat_change.api")
OPEN_PATHS = {"/health", "/docs", "/openapi.json"}
IMAGE_SUFFIXES = {".npy", ".tif", ".tiff"}
CHUNK = 1 << 20


@dataclass(frozen=True)
class Settings:
    checkpoint: Path | None = None
    max_pixels: int = 2_000_000
    max_upload_mb: int = 150
    threads: int | None = None
    api_keys: tuple[str, ...] = ()
    rate_per_minute: int = 20
    cors_origins: tuple[str, ...] = ()


def settings_from_env(env: Mapping[str, str] = os.environ) -> Settings:
    def split(name: str) -> tuple[str, ...]:
        return tuple(item.strip() for item in env.get(name, "").split(",") if item.strip())

    checkpoint = env.get("SAT_CHECKPOINT")
    return Settings(
        checkpoint=Path(checkpoint) if checkpoint else None,
        max_pixels=int(env.get("SAT_MAX_PIXELS", 2_000_000)),
        max_upload_mb=int(env.get("SAT_MAX_UPLOAD_MB", 150)),
        threads=int(env["SAT_THREADS"]) if env.get("SAT_THREADS") else None,
        api_keys=split("SAT_API_KEYS"),
        rate_per_minute=int(env.get("SAT_RATE_PER_MINUTE", 20)),
        cors_origins=split("SAT_CORS_ORIGINS"),
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def load_service_model(settings: Settings) -> tuple[SiameseChange, dict]:
    """The model and the facts ``/model`` reports. Fails with a plain message if the checkpoint is unusable."""
    if settings.checkpoint is None or not settings.checkpoint.is_file():
        raise RuntimeError("set SAT_CHECKPOINT to a head checkpoint file (see `python -m sat_change export-head`)")
    model = load_detector(settings.checkpoint)
    if not isinstance(model, SiameseChange):
        raise RuntimeError("SAT_CHECKPOINT must be a change-head checkpoint, not a self-supervised encoder")
    payload = torch.load(settings.checkpoint, map_location="cpu", weights_only=True)
    info = {
        "checkpoint_sha256": sha256_of(settings.checkpoint),
        "default_threshold": model.default_threshold,
        "bands": list(SSL4EO_BANDS),
        "max_pixels": settings.max_pixels,
        "release": payload.get("release", {}),
    }
    return model, info


class RateLimit:
    """At most ``per_minute`` calls per name in any 60 seconds. In memory, so it resets when the service restarts."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.calls: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, name: str) -> bool:
        now, recent = time.monotonic(), self.calls[name]
        while recent and now - recent[0] > 60:
            recent.popleft()
        if len(recent) >= self.per_minute:
            return False
        recent.append(now)
        return True


def matching_key(given: str | None, keys: tuple[str, ...]) -> str | None:
    """The configured key equal to ``given``, compared in constant time, or None."""
    found = None
    for key in keys:
        if given is not None and hmac.compare_digest(given.encode(), key.encode()):
            found = key
    return found


@contextmanager
def saved_upload(upload: UploadFile, limit_bytes: int) -> Iterator[Path]:
    """Copy an upload to a temporary file, stopping at ``limit_bytes``, and delete the file afterwards."""
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise HTTPException(422, f"{upload.filename!r}: send a .npy or GeoTIFF (.tif) file")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        path, size = Path(handle.name), 0
        try:
            for block in iter(lambda: upload.file.read(CHUNK), b""):
                size += len(block)
                if size > limit_bytes:
                    raise HTTPException(413, f"a file is larger than {limit_bytes // 2**20} MB")
                handle.write(block)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def check_scene(path: Path, max_pixels: int) -> None:
    try:
        _, height, width = image_shape(path)
    except Exception as exc:
        raise HTTPException(422, "could not read an uploaded image as a .npy or GeoTIFF file") from exc
    if height * width > max_pixels:
        raise HTTPException(413, f"the scene has {height * width} pixels; the limit is {max_pixels}")


def mask_png(mask: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
    return buffer.getvalue()


def score_npy(score: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, score.astype(np.float32))
    return buffer.getvalue()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or settings_from_env()
    busy = threading.Lock()
    limiter = RateLimit(settings.rate_per_minute)
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)  # only so /docs shows the key box

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.threads:
            torch.set_num_threads(settings.threads)
        app.state.model, app.state.info = load_service_model(settings)
        if not settings.api_keys:
            log.warning("no SAT_API_KEYS set: the service is open to anyone who can reach it")
        yield

    app = FastAPI(title="Satellite change detection", version="3.0", lifespan=lifespan)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        """Key, rate limit and body size are checked before the body is read, so a stranger cannot upload to us."""
        if request.url.path not in OPEN_PATHS:
            name = "open"
            if settings.api_keys:
                name = matching_key(request.headers.get("x-api-key"), settings.api_keys) or ""
                if not name:
                    return JSONResponse({"detail": "missing or wrong X-API-Key"}, status_code=401)
            if not limiter.allow(name):
                return JSONResponse({"detail": "rate limit reached; try again in a minute"}, status_code=429)
            if int(request.headers.get("content-length", 0)) > 2 * settings.max_upload_mb * 2**20 + CHUNK:
                return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                           allow_headers=["X-API-Key"])

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model", dependencies=[Depends(key_header)])
    def model_info(request: Request) -> dict:
        return request.app.state.info

    @app.post("/detect", dependencies=[Depends(key_header)])
    def detect(
        request: Request,
        before: Annotated[UploadFile, File()],
        after: Annotated[UploadFile, File()],
        threshold: Annotated[float | None, Form()] = None,
        output: Literal["summary", "mask", "score"] = "summary",
    ):
        if threshold is not None and not 0 <= threshold <= 1:
            raise HTTPException(422, "threshold must be between 0 and 1")
        if not busy.acquire(blocking=False):
            raise HTTPException(503, "another scene is being scored; try again shortly")
        try:
            limit = settings.max_upload_mb * 2**20
            with saved_upload(before, limit) as before_path, saved_upload(after, limit) as after_path:
                check_scene(before_path, settings.max_pixels)
                check_scene(after_path, settings.max_pixels)
                started = time.monotonic()
                try:
                    result = run_detection(request.app.state.model, before_path, after_path, threshold=threshold)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
            log.info("scored %s in %.1fs", result.mask.shape, time.monotonic() - started)
        finally:
            busy.release()
        if output == "mask":
            return Response(mask_png(result.mask), media_type="image/png")
        if output == "score":
            return Response(score_npy(result.score), media_type="application/octet-stream")
        height, width = result.mask.shape
        return {**result.summary(), "height": height, "width": width,
                "model_sha256": request.app.state.info["checkpoint_sha256"]}

    return app
