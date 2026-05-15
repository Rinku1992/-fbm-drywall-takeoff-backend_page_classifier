# GPU Exhaustion Fix - Implementation Guide

**Stable Diffusion ControlNet API - GCP Deployment Optimization**

---

## Executive Summary

Current deployment causes GPU to hit 100% usage due to inefficient model loading. Every container instance downloads and loads a 4GB Stable Diffusion model into GPU memory, causing memory exhaustion when multiple replicas spawn.

### Critical Issues

| Issue | Impact | Priority |
|-------|--------|----------|
| Model downloaded on every container start | 4GB per replica loaded into GPU | **CRITICAL** |
| No GPU memory management | OOM crashes and thrashing | **CRITICAL** |
| Inefficient Docker layers | Slow cold starts, wasted storage | HIGH |

---

## Task 1: Fix Dockerfile

### Objective
Remove model download from Docker build. Models will be stored in GCS bucket and mounted at runtime.

### Changes Required
1. Delete the model download RUN command
2. Merge duplicate apt-get layers
3. Add environment variables for model caching
4. Create model mount point directory
5. Add health check endpoint

### Implementation

Replace your current Dockerfile with:

```dockerfile
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080 \
    TRANSFORMERS_CACHE=/models \
    HF_HOME=/models \
    TORCH_HOME=/models

# Combine all apt dependencies in single layer
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    git \
    libssl-dev \
    libffi-dev \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps before copying code (better layer caching)
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create mount point for GCS bucket
RUN mkdir -p /models

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", \
     "--workers", "1", "--timeout-keep-alive", "300", "--log-level", "info"]
```

### Validation Steps
- Build image: `docker build -t sd-api:fixed .`
- Check image size reduction (should drop by ~4GB)
- Verify /models directory exists in container

---

## Task 2: Update Application Code (main.py)

### Objective
Implement application-level model caching with GPU memory management. Load model once on startup, not on every request.

### Changes Required
1. Add lifespan context manager for model loading
2. Implement GCS bucket model loading with fallback
3. Add GPU memory fraction limits
4. Add health check endpoint
5. Add inference timeout guards

### Implementation

Add the following code to `main.py`:

```python
import os
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from diffusers import StableDiffusionControlNetPipeline
from huggingface_hub import snapshot_download
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model instance
model = None

def load_model_from_storage():
    """Load model from GCS mount or download as fallback"""
    gcs_path = "/models/CompVis/stable-diffusion-v1-4"
    
    if os.path.exists(gcs_path):
        logger.info(f"Loading model from GCS mount: {gcs_path}")
        model_path = gcs_path
    else:
        logger.warning("GCS mount not found, downloading to /tmp")
        model_path = snapshot_download(
            repo_id='CompVis/stable-diffusion-v1-4',
            local_dir='/tmp/models/sd-v1-4'
        )
    
    # Load with GPU optimizations
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16,  # Half precision
        safety_checker=None  # Remove if not needed
    ).to("cuda")
    
    # Memory optimizations
    pipe.enable_attention_slicing()
    
    logger.info("Model loaded successfully")
    return pipe

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown"""
    global model
    
    # Startup
    logger.info("Starting model load...")
    
    if torch.cuda.is_available():
        # Limit GPU memory to 80% to prevent OOM
        torch.cuda.set_per_process_memory_fraction(0.8)
        logger.info("GPU memory fraction set to 0.8")
    
    model = load_model_from_storage()
    
    yield
    
    # Shutdown cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("GPU cache cleared")

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    gpu_mem = None
    if torch.cuda.is_available():
        gpu_mem = {
            "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2)
        }
    
    return {"status": "healthy", "model_loaded": True, "gpu_memory": gpu_mem}

# Your existing inference endpoints here
# Use the global 'model' variable instead of loading it per-request
```

### Validation Steps
- Run locally: `docker run --gpus all -p 8080:8080 sd-api:fixed`
- Check health endpoint: `curl http://localhost:8080/health`
- Verify GPU memory shows in health response
- Send test inference request

---

## Task 3: GCP Infrastructure Setup

### Objective
Set up GCS bucket for model storage and configure Cloud Run service with proper GPU limits and autoscaling.

### Step 3.1: Create and Populate GCS Bucket

Run these commands to create bucket and upload model:

```bash
# Set your project ID
export PROJECT_ID=your-gcp-project-id
export BUCKET_NAME=sd-models-${PROJECT_ID}

# Create bucket
gsutil mb -p ${PROJECT_ID} -l us-central1 gs://${BUCKET_NAME}

# Download model locally first (one-time)
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download(repo_id='CompVis/stable-diffusion-v1-4', \
  local_dir='./models/CompVis/stable-diffusion-v1-4')"

# Upload to GCS
gsutil -m cp -r ./models/* gs://${BUCKET_NAME}/

# Verify upload
gsutil ls -r gs://${BUCKET_NAME}/CompVis/stable-diffusion-v1-4/
```

### Step 3.2: Deploy Cloud Run Service

Create `service.yaml` with the following configuration:

```yaml
apiVersion: serving.knative.dev/v1
kind: Service
metadata:
  name: sd-controlnet-api
  annotations:
    run.googleapis.com/launch-stage: BETA
spec:
  template:
    metadata:
      annotations:
        run.googleapis.com/execution-environment: gen2
        autoscaling.knative.dev/maxScale: '3'
        autoscaling.knative.dev/minScale: '1'
    spec:
      containerConcurrency: 1
      timeoutSeconds: 600
      containers:
      - image: gcr.io/PROJECT_ID/sd-api:latest
        resources:
          limits:
            memory: 16Gi
            nvidia.com/gpu: '1'
            cpu: '4'
        volumeMounts:
        - name: models
          mountPath: /models
          readOnly: true
      volumes:
      - name: models
        csi:
          driver: gcsfuse.run.googleapis.com
          readOnly: true
          volumeAttributes:
            bucketName: BUCKET_NAME
```

Deploy with:

```bash
# Build and push image
docker build -t gcr.io/${PROJECT_ID}/sd-api:latest .
docker push gcr.io/${PROJECT_ID}/sd-api:latest

# Replace placeholders in service.yaml
sed -i "s/PROJECT_ID/${PROJECT_ID}/g" service.yaml
sed -i "s/BUCKET_NAME/${BUCKET_NAME}/g" service.yaml

# Deploy
gcloud run services replace service.yaml --region us-central1
```

### Configuration Explanation

| Setting | Purpose |
|---------|---------|
| `minScale: 1` | Keep one instance warm to avoid cold start model loading |
| `maxScale: 3` | Limit replicas to control GPU costs and prevent memory exhaustion |
| `containerConcurrency: 1` | One request at a time per container to prevent GPU memory pileup |
| GCS mount | Models loaded from bucket instead of downloading per-container |

### Validation Steps
- Check service status: `gcloud run services describe sd-controlnet-api --region us-central1`
- View logs: `gcloud logging read "resource.type=cloud_run_revision" --limit 50`
- Test health endpoint from Cloud Run URL
- Monitor GPU usage in Cloud Console > Cloud Run > Metrics

---

## Task 4: Add Monitoring and Observability

### Objective
Add Prometheus metrics to track GPU usage, request latency, and model performance.

### Implementation

Add to `requirements.txt`:

```
prometheus-fastapi-instrumentator==6.1.0
```

Add to `main.py`:

```python
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Gauge

# Create custom GPU metrics
gpu_memory_allocated = Gauge(
    'gpu_memory_allocated_bytes',
    'GPU memory allocated in bytes'
)

gpu_memory_reserved = Gauge(
    'gpu_memory_reserved_bytes',
    'GPU memory reserved in bytes'
)

# Initialize Prometheus instrumentation
Instrumentator().instrument(app).expose(app)

# Update GPU metrics after each inference
def update_gpu_metrics():
    if torch.cuda.is_available():
        gpu_memory_allocated.set(torch.cuda.memory_allocated())
        gpu_memory_reserved.set(torch.cuda.memory_reserved())

# Call update_gpu_metrics() after each inference
```

Access metrics at: `http://your-service-url/metrics`

---

## Task 5: Testing and Validation

### Pre-Deployment Checklist

- [ ] Dockerfile builds without errors
- [ ] Image size reduced by ~4GB
- [ ] GCS bucket created and models uploaded
- [ ] Health endpoint returns 200 with GPU metrics
- [ ] Model loads from GCS mount (check logs)
- [ ] Single inference request completes successfully
- [ ] Prometheus metrics endpoint accessible
- [ ] GPU memory stays under 80% during inference

### Load Testing

Run concurrent requests to verify autoscaling behavior:

```bash
# Install hey load testing tool
go install github.com/rakyll/hey@latest

# Run 10 requests with 2 concurrent workers
hey -n 10 -c 2 -m POST \
  -H "Content-Type: application/json" \
  -d '{"prompt": "test"}' \
  https://your-service-url/inference
```

**Expected behavior:**
- First request: ~5-10s (warm instance)
- Subsequent requests on same instance: 2-5s
- New replica spin-up when concurrency > containerConcurrency
- GPU memory stable, no OOM errors

---

## Troubleshooting

### Issue: Model not loading from GCS

**Symptoms:** Logs show "GCS mount not found, downloading to /tmp"

**Solution:**
- Verify GCS bucket exists: `gsutil ls gs://BUCKET_NAME`
- Check service account has Storage Object Viewer role
- Verify volume mount in service.yaml matches bucket name

### Issue: GPU OOM during inference

**Symptoms:** RuntimeError: CUDA out of memory

**Solution:**
- Reduce memory_fraction from 0.8 to 0.7 in lifespan function
- Add `torch.cuda.empty_cache()` after each inference
- Verify containerConcurrency is set to 1
- Check if multiple models are being loaded (should only be one global instance)

### Issue: Slow cold starts

**Symptoms:** First request takes 30+ seconds

**Solution:**
- Verify minScale is set to 1 to keep warm instance
- Check if model is loading from GCS (should be faster than download)
- Consider using container image streaming (beta feature in Cloud Run)

---

## Next Steps After Implementation

1. Set up Cloud Monitoring alerts for GPU utilization > 90%
2. Configure log-based metrics for OOM errors
3. Implement request queuing for handling traffic spikes
4. Add circuit breaker pattern for graceful degradation
5. Consider model quantization (int8) for further memory reduction

---

## Why Your GPU Hits 100%

**Current state:**
1. Request arrives → cold start
2. Container spins up → downloads 4GB model (RUN step already done, but model not in GPU yet)
3. Model loads to GPU (~4GB VRAM)
4. Second request arrives before first finishes → GCP spins up replica #2
5. Replica #2 also loads model → another 4GB
6. GPU runs out of memory → thrashing/crashes

**With fixes:**
1. Model pre-loaded in GCS bucket
2. Container mounts bucket (no download)
3. Lifespan loads model once on startup
4. `minScale: 1` keeps one warm instance
5. `containerConcurrency: 1` prevents request pileup
6. GPU memory capped at 80% per process

---

**Questions or issues? Contact your GCP architect or file a support ticket.**
