"""
Drywall Page Classifier — Cloud Run service entry point.

Replaces the classification responsibility of the Vertex AI Gemini call in
drywall-takeoff-3d/helper.py:classify_plan. The LLM still produces
mask_factor and bounding_box_offsets (via a modified prompt — see the
drywall-takeoff-3d patch), and our service produces plan_type. Both run
in parallel from the caller's perspective.

Endpoint:
    POST /classify_pages
    Content-Type: multipart/form-data

    Form fields:
        metadata:  JSON string -- {"page_numbers": [0, 1, 2, ...]}
        images:    one or more PNG files (binary)

    The number of images MUST equal len(page_numbers), and they MUST be
    sent in the same order as the page_numbers entries.

    Returns:
        JSON matching ClassifyResponse — list of PagePrediction, one per
        input image, in the same order.
"""
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import List

from fastapi import (
    FastAPI, HTTPException, status,
    UploadFile, File, Form,
)

from .schemas import ClassifyResponse, RequestMetadata
from .inference import PageClassifier
from .config import MODEL_CHECKPOINT_PATH, MAX_IMAGES_PER_REQUEST


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("classifier")

# Loaded once at startup
classifier: PageClassifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model + warmup. Shutdown: nothing (Cloud Run kills us)."""
    global classifier
    logger.info("=" * 60)
    logger.info("Starting drywall-page-classifier service")
    logger.info("=" * 60)

    t0 = time.time()
    logger.info(f"Loading model from {MODEL_CHECKPOINT_PATH}...")
    classifier = PageClassifier(MODEL_CHECKPOINT_PATH)
    logger.info(f"Model loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    classifier.warmup()
    logger.info(f"Warmup forward pass completed in {time.time() - t0:.1f}s")

    logger.info("Service ready to accept requests")
    yield
    logger.info("Service shutting down")


app = FastAPI(
    title="Drywall Page Classifier",
    version="1.0.0",
    description="ConvNeXt-Small architectural page classifier "
                "(in-house replacement for Gemini classification).",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"service": "drywall-page-classifier", "version": "1.0.0"}


@app.get("/healthz")
def healthz():
    """
    Cloud Run startup + liveness probe.
    Returns 200 only when the model is loaded.
    """
    if classifier is None or not classifier.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded yet",
        )
    return {"status": "ready"}


@app.post("/classify_pages", response_model=ClassifyResponse)
async def classify_pages(
    metadata: str = Form(...),
    images: List[UploadFile] = File(...),
):
    """
    Multipart endpoint:
      - metadata: JSON string e.g. {"page_numbers": [0, 1, 2]}
      - images: 1..N PNG files, parallel order with page_numbers

    Returns ClassifyResponse with one PagePrediction per image.
    """
    if classifier is None or not classifier.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready",
        )

    t_start = time.time()

    # ─── Parse metadata ───────────────────────────────────────
    try:
        metadata_dict = json.loads(metadata)
        meta = RequestMetadata(**metadata_dict)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid metadata JSON: {e}",
        )

    # ─── Validate length match ────────────────────────────────
    if len(images) != len(meta.page_numbers):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Number of images ({len(images)}) does not match number of "
                f"page_numbers ({len(meta.page_numbers)})"
            ),
        )

    if len(images) > MAX_IMAGES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Too many images per request: {len(images)} > "
                f"MAX_IMAGES_PER_REQUEST={MAX_IMAGES_PER_REQUEST}. "
                f"Split into smaller batches."
            ),
        )

    request_id = f"batch_size={len(images)}"
    logger.info(f"[{request_id}] /classify_pages received")

    # ─── Read all image bytes ─────────────────────────────────
    try:
        image_bytes_list = []
        total_bytes = 0
        for img in images:
            data = await img.read()
            image_bytes_list.append(data)
            total_bytes += len(data)
        logger.info(f"[{request_id}] received {total_bytes / 1e6:.1f} MB across "
                    f"{len(images)} images")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded images: {e}",
        )

    # ─── Classify ─────────────────────────────────────────────
    try:
        t0 = time.time()
        predictions = classifier.classify_images(
            image_bytes_list=image_bytes_list,
            page_numbers=meta.page_numbers,
        )
        inference_time = time.time() - t0
        logger.info(f"[{request_id}] inference: {inference_time:.2f}s "
                    f"({inference_time/len(images)*1000:.0f}ms/page)")
    except Exception as e:
        logger.exception(f"[{request_id}] inference failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {e}",
        )

    total_time = time.time() - t_start
    logger.info(f"[{request_id}] complete in {total_time:.2f}s")

    return ClassifyResponse(
        pages=predictions,
        inference_time_seconds=round(inference_time, 3),
        total_time_seconds=round(total_time, 3),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
