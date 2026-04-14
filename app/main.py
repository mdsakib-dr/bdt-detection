"""
main.py
-------
FastAPI REST API for Bangladeshi Taka Note Detection.

Endpoints
---------
GET  /          → Health check & API info
GET  /health    → Liveness probe (used by Docker / cloud platforms)
POST /predict   → Run denomination detection on an uploaded image

Usage
-----
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, status, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List

from app.inference import load_model, run_inference

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Accepted MIME types ───────────────────────────────────────────────────────
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


# ── Pydantic response schemas ─────────────────────────────────────────────────
class Detection(BaseModel):
    """Single detected denomination."""

    class_name: str = Field(..., alias="class", description="Denomination label, e.g. taka_100")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence (0–1)")
    bbox: List[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box [x_min, y_min, x_max, y_max] in pixels",
    )

    class Config:
        populate_by_name = True  # allows both alias and field name


class PredictResponse(BaseModel):
    """Full /predict response body."""

    status: str = "success"
    filename: str
    detections: List[Detection]
    total_detected: int
    inference_time_ms: float = Field(..., description="Server-side inference latency in ms")


class ErrorResponse(BaseModel):
    status: str = "error"
    detail: str


# ── Lifespan: warm up model at startup ───────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load the YOLOv8 model when the server starts."""
    logger.info("Loading YOLOv8 model on startup …")
    try:
        load_model()
        logger.info("Model ready.")
    except FileNotFoundError as exc:
        logger.warning(f"Model weights not found at startup: {exc}")
        logger.warning("Place best.pt in the model/ directory before sending requests.")
    yield
    logger.info("Shutting down BDT Detection API.")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Bangladeshi Taka Note Detection API",
    description=(
        "Detect Bangladeshi Taka banknote denominations in images using a "
        "YOLOv8 model trained in Phase-1. Send a JPEG or PNG image to "
        "**/predict** and receive detected denomination names, confidence "
        "scores, and bounding box coordinates."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Middleware: log every request ─────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(f"{request.method} {request.url.path}  {response.status_code}  {elapsed:.1f}ms")
    return response


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get(
    "/",
    summary="API root",
    tags=["Info"],
)
async def root():
    """Returns a brief description and available endpoints."""
    return {
        "name": "Bangladeshi Taka Note Detection API",
        "version": "1.0.0",
        "endpoints": {
            "GET  /health":  "Liveness probe",
            "POST /predict": "Detect denomination(s) in an uploaded image",
            "GET  /docs":    "Interactive Swagger UI",
        },
    }


@app.get(
    "/health",
    summary="Health check",
    tags=["Info"],
)
async def health():
    """Liveness probe — returns 200 when the server is running."""
    return {"status": "ok"}


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Detect Taka denominations in an image",
    tags=["Detection"],
    responses={
        200: {"description": "Detection results"},
        400: {"model": ErrorResponse, "description": "Invalid input (wrong file type / missing file)"},
        413: {"model": ErrorResponse, "description": "File too large"},
        422: {"model": ErrorResponse, "description": "Unprocessable entity"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def predict(
    file: UploadFile = File(..., description="JPEG or PNG image of a Taka banknote"),
    conf: float = 0.25,
    iou: float = 0.45,
):
    """
    Upload a JPEG / PNG image and receive:

    - **detections**: list of detected denominations with confidence + bounding box
    - **total_detected**: number of detections
    - **inference_time_ms**: server-side latency in milliseconds

    **conf** (0–1): minimum confidence threshold (default 0.25)
    **iou** (0–1): IoU threshold for NMS (default 0.45)
    """
    # ── 1. Validate file presence ──────────────────────────────────────────
    if file is None or file.filename == "":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No image file provided. Send a JPEG or PNG as form-data key 'file'.",
        )

    # ── 2. Validate content type ───────────────────────────────────────────
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type '{content_type}'. "
                f"Accepted types: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}."
            ),
        )

    # ── 3. Read file bytes ─────────────────────────────────────────────────
    raw_bytes = await file.read()

    # ── 4. Validate file size ──────────────────────────────────────────────
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
        )

    if len(raw_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    # ── 5. Validate conf / iou ranges ─────────────────────────────────────
    if not (0.0 < conf <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'conf' must be between 0 (exclusive) and 1 (inclusive).",
        )
    if not (0.0 < iou <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'iou' must be between 0 (exclusive) and 1 (inclusive).",
        )

    # ── 6. Run inference ───────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()
        raw_detections = run_inference(raw_bytes, conf_threshold=conf, iou_threshold=iou)
        inference_ms = (time.perf_counter() - t0) * 1000
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected error during inference")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {str(exc)}",
        )

    # ── 7. Build response ──────────────────────────────────────────────────
    detections = [
        Detection(**{"class": d["class"], "confidence": d["confidence"], "bbox": d["bbox"]})
        for d in raw_detections
    ]

    return PredictResponse(
        filename=file.filename or "unknown",
        detections=detections,
        total_detected=len(detections),
        inference_time_ms=round(inference_ms, 2),
    )


# ── Custom exception handler for cleaner error JSON ──────────────────────────
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "detail": exc.detail},
    )
