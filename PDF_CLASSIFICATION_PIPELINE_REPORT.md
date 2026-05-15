OK so the working tree is checked out to `main`, but the branch named in env is "fix/wall-detector-gcs-model-loading". service.yaml exists on the branch tip b1a4c14 - I already have its content. Now I have enough. Let me produce the report.

---

# Drywall-Takeoff Backend Architecture Investigation Report

## 1. SERVICE BOUNDARIES

The repo contains exactly **3 Cloud Run services**, each in its own directory under the repo root (`README.md:1` is just an image embed and offers no description).

### 1a. `drywall-takeoff-3d/` — Orchestrator / API Gateway
- **Entry point**: `drywall-takeoff-3d/main.py` (FastAPI app instantiated at `drywall-takeoff-3d/main.py:713`)
- **Role**: User-facing orchestrator. Owns project/plan CRUD, generates the PDF upload signed URL, kicks off page classification + preview, fans out per-page work to the 2D service, computes 3D models + takeoffs, returns all UI payloads.
- **HTTP endpoints** (all `POST` unless noted):
  - `/generate_project` (`main.py:743`) — insert new project row in BigQuery
  - `/load_projects` (`main.py:766`) — list all projects
  - `/load_project_plans` (`main.py:786`) — list plans for one project
  - `/generate_floorplan_upload_signed_URL` (`main.py:833`) — returns v4-signed PUT URL into GCS for direct upload
  - `/load_plan_pages` (`main.py:870`) — list pages for one plan with signed GET URLs
  - `/floorplan_to_preview` (`main.py:930`) — **the LLM classification entry point**: pulls PDF from GCS, calls Vertex AI Gemini, returns per-page preview metadata
  - `/floorplan_to_2d` (`main.py:978`) — fan-out per-page invocation of `floorplan-to-structured-2d`, polls Pub/Sub for completion, returns aggregated 2D model
  - `/load_2d_revision` (`main.py:1120`), `/load_available_revision_numbers_2d` (`main.py:1143`), `/load_2d_all` (`main.py:1167`), `/update_floorplan_to_2d` (`main.py:1265`)
  - `/update_scale` (`main.py:1288`), `/load_scale` (`main.py:1308`)
  - `/floorplan_to_3d` (`main.py:1327`) — 3D extrapolation (no LLM here)
  - `/load_3d_revision` (`main.py:1375`), `/load_available_revision_numbers_3d` (`main.py:1399`), `/load_3d_all` (`main.py:1424`), `/update_floorplan_to_3d` (`main.py:1461`)
  - `/generate_drywall_overlaid_floorplan_download_signed_URL` (`main.py:1483`)
  - `/remove_floorplan` (`main.py:1535`)
  - `/load_waste_average` (`main.py:1556`)
  - `/compute_takeoff` (`main.py:1585`)
  - `GET /insert_templates` (`main.py:1731`) — admin: imports drywall SKU Excel into BigQuery
- **Calls out to**:
  - Vertex AI Gemini (via `vertexai.generative_models.GenerativeModel`, `helper.py:30`, used in `helper.py:269-294` and `helper.py:420-474`)
  - GCS (`google.cloud.storage.Client`, `main.py:11`) — read PDFs, write previews, signed URLs
  - BigQuery (`google.cloud.bigquery`, `main.py:27`) — all metadata + models tables
  - Pub/Sub subscriber (`helper.py:237-267`) — pulls completion messages from topic `floorplan_extraction_in_progress`
  - `floorplan-to-structured-2d` Cloud Run (via signed ID token; URL in `gcp.yaml:68`)

### 1b. `floorplan-to-structured-2d/` — Per-page 2D model builder
- **Entry point**: `floorplan-to-structured-2d/main.py` (FastAPI app at `main.py:194`)
- **Role**: Receives one page at a time. Renders the floorplan page from PDF (DPI 400), POSTs to wall-detector for segmentation, runs OCR transcription, calls Vertex AI Gemini multiple times (drywall predictor, scale detector, wall rectifier, shape rectifier), builds the structured walls/polygons JSON, writes it to BigQuery, publishes a Pub/Sub completion message.
- **HTTP endpoints**:
  - `POST /floorplan_to_structured_2d` (`main.py:207`) — the only endpoint; accepts `project_id`, `user_id`, `plan_id`, `page_number`, `mask_factor`, `bounding_box_offsets`, `elevation_pages`
- **Calls out to**:
  - `wall-detector` Cloud Run (`main.py:48-101`, URL in `floorplan-to-structured-2d/gcp.yaml:65`)
  - Vertex AI Gemini (4 separate cached models: `modeller_2d.py:67-100`)
  - GCS, BigQuery, Pub/Sub publisher (topic `floorplan_extraction_in_progress`, `gcp.yaml:57`)
  - Google Cloud Vision OCR via `transcriber.py`/`Transcriber` (`helper.py:31`, `requirements.txt:7`)

### 1c. `wall-detector/` — Pure ML inference (Stable Diffusion + ControlNet)
- **Entry point**: `wall-detector/main.py` (FastAPI app at `main.py:67`)
- **Role**: Takes a floorplan PNG from GCS, runs a fine-tuned ControlNet (`checkpoint-200000/controlnet`) on top of Stable Diffusion 1.4 to produce a binary wall-segmentation mask, writes it back to GCS, returns the GCS URI.
- **HTTP endpoints**:
  - `POST /detect_wall` (`main.py:79`) — body: `project_id`, `plan_id`, `user_id`, `page_number`, `mask`
- **Calls out to**: GCS only. No LLM, no BigQuery. (`main.py:11`)

---

## 2. PDF UPLOAD FLOW

### Step 1 — Get a signed PUT URL
UI calls `POST /generate_floorplan_upload_signed_URL` on **drywall-takeoff-3d**. Implementation `main.py:833-867`:

```python
client = CloudStorageClient()
bucket = client.bucket(CREDENTIALS["CloudStorage"]["bucket_name"])
blob_path = f"{project_id.lower()}/{payload_plan.plan_id.lower()}/floor_plan.PDF"
blob = bucket.blob(blob_path)
url = blob.generate_signed_url(
    version="v4",
    expiration=timedelta(minutes=CREDENTIALS["CloudStorage"]["expiration_in_minutes"]),
    method="PUT",
    content_type="application/octet-stream",
)
```

- **Bucket**: `drywall-takeoff-artifacts-dev` (`drywall-takeoff-3d/config/gcp.yaml:42`)
- **PDF object path**: `gs://drywall-takeoff-artifacts-dev/{project_id_lower}/{plan_id_lower}/floor_plan.PDF`
- UI then uploads the PDF directly to GCS via that URL.

### Step 2 — Preview generation (PDF → PNG + LLM classification)
UI calls `POST /floorplan_to_preview` (`drywall-takeoff-3d/main.py:930`):
1. Download PDF: `main.py:69-76`, `download_floorplan` reads `gs://.../{project_id}/{plan_id}/floor_plan.PDF` to `/tmp/floor_plan.PDF`.
2. Count pages with `pdfinfo_from_path` (`main.py:959`).
3. Build batches of 10 pages (`main.py:603`).
4. For each batch, call `floorplan_to_pages` (`helper.py:476`):

```python
def floorplan_to_pages(credentials, project_id, plan_id, client_ip_address, pdf_path, page_batch, **vertex_ai_client):
    floor_plan_paths_preprocessed = list()
    futures = list()
    with ThreadPoolExecutor(max_workers=10) as executor:
        for page_number in page_batch:
            future = executor.submit(
                preprocess,
                pdf_path,
                page_number
            )
            futures.append(future)
    for future in futures:
        floor_plan_paths_preprocessed.append(future.result())
    plan_types = classify_plan(credentials, client_ip_address, floor_plan_paths_preprocessed, page_batch, **vertex_ai_client)
    for floor_plan_path_preprocessed in floor_plan_paths_preprocessed:
        upload_floorplan(floor_plan_path_preprocessed, plan_id, project_id, credentials, index=str(page_number).zfill(4))
    return floor_plan_paths_preprocessed, plan_types
```

### PDF → PNG conversion
**drywall-takeoff-3d/preprocessing.py:1-25** — uses `pdf2image.convert_from_path` at **DPI 300**:

```python
def process_page(pdf_path, page_index, image_path_page):
    pdf_page = convert_from_path(
        pdf_path,
        dpi=300,
        first_page=page_index+1,
        last_page=page_index+1
    )[0]
    save(pdf_page, image_path_page)
    del pdf_page

def preprocess(pdf_path, page_index, image_path="/tmp/floor_plan.png"):
    image_path = Path(image_path)
    image_path_page = image_path.parent.joinpath(image_path.stem).with_suffix(f".{str(page_index).zfill(2)}{image_path.suffix}")
    process_page(pdf_path, page_index, image_path_page)
    return image_path_page
```

Local output path: `/tmp/floor_plan.{NN}.png` (NN = zero-padded page index).

The PNG is then uploaded to GCS by `upload_floorplan` (`drywall-takeoff-3d/helper.py:65-86`) under the same scheme used everywhere:

```python
blob_path = f"{project_id.lower()}/{plan_id.lower()}/{index}/{blob_object_name}"
```

So **`gs://drywall-takeoff-artifacts-dev/{project_id}/{plan_id}/{page_number_zfill_4}/floor_plan.png`**.

Note: The 2D service later re-renders the same page **at DPI 400** with extra sharpening (`floorplan-to-structured-2d/preprocessing.py:6-32`) — a different render than the preview PNG. The 2D-service-re-rendered PNG overwrites the preview PNG at the same GCS path (`main.py:178` calls `upload_floorplan(floor_plan_path_preprocessed, ...)` with `index=str(page_number).zfill(4)`). The wall-detector then reads `gs://.../{page_zfill_4}/floor_plan.png` (`wall-detector/main.py:97`).

After classification, also written:
- SVG render of the page: `gs://.../{page_zfill_4}/scaled_floor_plan.svg` (`drywall-takeoff-3d/main.py:626-629`)
- SVG thumbnail (256x256 LANCZOS): `gs://.../{page_zfill_4}/scaled_floor_plan_thumbnail.svg` (`main.py:638-644`)

### GCS structure summary

```
gs://drywall-takeoff-artifacts-dev/
  {project_id_lower}/
    {plan_id_lower}/
      floor_plan.PDF                                          # original upload
      {NNNN}/                                                  # zero-padded page number (4 digits)
        floor_plan.png                                         # rendered page (DPI 400, re-rendered by 2D service)
        scaled_floor_plan.svg
        scaled_floor_plan_thumbnail.svg
        wall_detected.png                                      # mask returned by wall-detector
        floor_plan_wall_segmented_{NNNN}.png                   # local-only copy name on 2D service
```

(Bucket structure derived from `drywall-takeoff-3d/helper.py:65-86`, `floorplan-to-structured-2d/helper.py:93-114`, `wall-detector/main.py:16-24,97`.)

---

## 3. THE LLM CLASSIFICATION CALL (most important)

This is the call you are looking to replace with a ConvNeXt model.

### Where it lives
- File: `drywall-takeoff-3d/helper.py`
- Function: `classify_plan` at `helper.py:420-474`
- Invoked from `floorplan_to_pages` at `helper.py:489`, which is called by `floorplan_to_preview_pages` (`drywall-takeoff-3d/main.py:587-672`), which is the body of `POST /floorplan_to_preview` (`main.py:930-975`).

### Provider, model, region
- **Provider**: **Vertex AI** (Google Cloud Generative AI) via the `vertexai` Python SDK (`requirements.txt:11`: `vertexai==1.43.0`).
- **Model name string**: `gemini-2.5-flash` — `drywall-takeoff-3d/config/gcp.yaml:8`:

```yaml
VertexAI:
    service_account_key: *service_drywall_account_key
    llm:
        model_name: gemini-2.5-flash
```

- **Region**: dynamic, computed per request via geoip (`helper.py:296-321`). Defaults to `us-central1`. Caller’s IP is read from header `X-Client-IP` (`main.py:962`).
- **Generation config** (`gcp.yaml:33-39`):

```yaml
parameters:
    temperature: 0
    seed: 0
    top_p: 0.1
    top_k: 1
    response_mime_type: application/json
max_retry: 5
```

### Construction of the model
`helper.py:269-294`:

```python
def load_vertex_ai_client(credentials, ip_address, prompts=None, default_region="us-central1"):
    with open(credentials["VertexAI"]["service_account_key"], 'r') as f:
        project_id = json.load(f)["project_id"]
    region = load_nearest_region(...)
    vertexai.init(project=project_id, location=region)
    vertex_ai_client = lambda system_instruction: GenerativeModel(
        credentials["VertexAI"]["llm"]["model_name"],
        system_instruction=system_instruction
    )
    is_cached = False
    if prompts and GenerativeModel(credentials["VertexAI"]["llm"]["model_name"]).count_tokens(prompts).total_tokens >= 1024:
        is_cached = True
        cached_content = CachedContent.create(
            model_name=credentials["VertexAI"]["llm"]["model_name"],
            contents=prompts,
            ttl=datetime.timedelta(hours=5),
            display_name="drywall_predictor_cache"
        )
        vertex_ai_client = GenerativeModel.from_cached_content(cached_content)
    generation_config = credentials["VertexAI"]["llm"]["parameters"]
    return vertex_ai_client, generation_config, is_cached
```

So the classifier prompt is **context-cached** (Vertex AI Caching, 5-hour TTL) if it is ≥1024 tokens. The classifier prompt definitely exceeds this.

### The exact prompt (verbatim, `drywall-takeoff-3d/prompts.py:188-283`)

```text
    You are an expert architectural drawing classifier.
 
    PROVIDED:
        A LIST of pages extracted from an architectural construction plan project document.
        Each page is provided in PNG format and is associated with a unique `page_number`.
 
    TASK:
        For EACH page independently, classify the construction drawing into ONE or MORE of the following categories:

            - FLOOR_PLAN
            - ROOF_PLAN
            - ELECTRICAL_PLAN
            - FOUNDATION_PLAN
            - ELEVATION_PLAN
            - NOT_ARCHITECTURAL_PLAN

    INSTRUCTIONS:
        - Process EACH page independently. Do NOT mix information across pages.
        - For every page:
            - Choose one or more categories from the allowed list.
            - Use architectural conventions (symbols, annotations, layout, views).
            - Consider labels, dimensions, symbols, and drawing orientation.

        MASK FACTOR:
            - A page containing architectural plans usually has metadata text in stray sections (right and bottom).
            - Compute:
                - `horizontal`: fraction [0, 1] of width occupied by right-side metadata
                - `vertical`: fraction [0, 1] of height occupied by bottom metadata
                - Generate the horizontal `mask_factor` (boundary -> [0, 1]) of the image by determining the fraction of the total width of the image that contains text information and isolated from the architecture drawing on the page on the right-most section of the page.
                - Generate the vertical `mask_factor` (boundary -> [0, 1]) of the image by determining the fraction of the total height of the image that contains text information and isolated from the architecture drawing on the page on the bottom-most section of the page.

        MULTIPLE DRAWINGS PER PAGE:
            - A page may contain one or more architectural drawings.
            - For EACH drawing:
                - Compute bounding box offsets:
                    - `offset_top_left` (x, y) in [0, 1]
                    - `offset_bottom_right` (x, y) in [0, 1]
                - Origin is TOP-LEFT of the page.
                - Bounding boxes must tightly enclose the drawing + relevant annotations (excluding page borders).
                - REMEMBER, `TOPMOST-LEFTMOST` of the page is considered as the origin to compute the bounding box offset from.
                - The offsets should be computed in fraction [0, 1] to represent the bounding box. If a `TOP-LEFT` of a bounding box lies in a point which is at a distance of 0.5 of the total width of the page from the origin in X-direction (towards `RIGHT`) and at a distance of 0.25 of the total height of the page from the origin in Y-direction (towards `DOWN`), then the `TOP-LEFT` offset of the bounding box should be (0.5, 0.25). In a SIMILAR way, If a `BOTTOM-RIGHT` of a bounding box lies in a point which is at a distance of 0.85 of the total width of the page from the origin in X-direction (towards `RIGHT`) and at a distance of 0.75 of the total height of the page from the origin in Y-direction (towards `DOWN`), then the `BOTTOM-RIGHT` offset of the bounding box should be (0.85, 0.75).
                - STRICTLY REMEMBER, the visual grounding computed for each of the drawings should be precise, such that it tightly encloses that drawing while capturing its relevant outermost lines (dimension lines, wall lines or any extended artifact but excluding the margin-lines / outermost bounding-box lines) and the title of the drawing (if present in the neighborhood).
                - Identify the title of each of the available/identified architecture drawings, typically found at the bottom of each of the drawings and associate it to the respective visual-grounding/bounding-box offsets.
                    - If respective drawing titles cannot be identified, use the title as `FLOOR_PLAN_<unique_identification_number>` with unique identification number for each of the identified architecture drawings.
                    - STRICTLY REMEMBER, the titles must be unique. If duplicate titles are observed across the identified architecture drawings, add alpha-numerical suffixes to ensure they are unique.
                - Identify the plan category for each of the identified plans.

        TITLES:
            - Identify title of each drawing (typically bottom of drawing).
            - If not found:
                → use `FLOOR_PLAN_<unique_id>`
            - Titles MUST be unique per page (append suffix if needed).

        PLAN TYPE PER DRAWING:
            - Assign a plan_type for EACH bounding box independently.
 
        GENERAL RULES:
            - Base decisions ONLY on visible evidence.
            - Do NOT hallucinate.
            - If uncertain → choose most defensible category.
            - If no architectural content → NOT_ARCHITECTURAL_PLAN.

    OUTPUT:
        Return a LIST of results, one per page.

        **STRICTLY**
        - Do NOT generate any text outside JSON.
        - The number of output objects MUST equal the number of input pages.
        - Each page MUST have a non-empty `bounding_box_offsets`.
        - Refer the `FORMAT` as a template for reference and ensure to replace every consecutive pair of open/closed curly braces with a single one during the generation of the output.

        FORMAT:
            {{
                "pages": [
                    {{
                        "page_number": <int>,
                        "plan_type": [
                            "<FLOOR_PLAN|ROOF_PLAN|ELECTRICAL_PLAN|FOUNDATION_PLAN|ELEVATION_PLAN|NOT_ARCHITECTURAL_PLAN>"
                        ],
                        "mask_factor": {{
                            "horizontal": <float>,
                            "vertical": <float>
                        }},
                        "bounding_box_offsets": [
                            {{
                                "offset_top_left": [<float>, <float>],
                                "offset_bottom_right": [<float>, <float>],
                                "title": "<string>",
                                "plan_type": "<FLOOR_PLAN|ROOF_PLAN|ELECTRICAL_PLAN|FOUNDATION_PLAN|ELEVATION_PLAN|NOT_ARCHITECTURAL_PLAN>"
                            }}
                        ]
                    }}
                ]
            }}
```

The prompt is used as the **system instruction** (when uncached) or as the cached content (when cached). There is no separate "user" prompt aside from the page identifier + image data parts (see below).

### Dispatching: serial / parallel / batched?
**Batched** — multiple pages are sent in a *single* Gemini call. From `drywall-takeoff-3d/main.py:597-619`:

```python
def floorplan_to_preview_pages(
    credentials,
    project_id,
    plan_id,
    user_id,
    n_pages,
    ip_address,
    pdf_path,
    bigquery_client,
    batch_size=10,
):
    vertex_ai_client, vertex_ai_generation_config, is_cached = load_vertex_ai_client(
        credentials,
        ip_address,
        prompts=[ARCHITECTURAL_DRAWING_CLASSIFIER]
    )
    page_batches = [list(range(batch_index * batch_size, batch_index * batch_size + batch_size)) for batch_index in range(n_pages // batch_size)]
    page_batches += [list(range(n_pages - (n_pages % batch_size), n_pages))]
    ...
    for page_batch in page_batches:
        floor_plan_processed_paths, pages = floorplan_to_pages(
            credentials,
            project_id,
            plan_id,
            ip_address,
            pdf_path,
            page_batch,
            vertex_ai_client=vertex_ai_client,
            vertex_ai_generation_config=vertex_ai_generation_config,
            is_cached=is_cached
        )
```

Each batch (default size 10) is rendered concurrently with a `ThreadPoolExecutor(max_workers=10)` (`helper.py:479`), then all 10 page images are stuffed into one `Content(role="user", parts=...)` and sent to Gemini in one go. Batches themselves are processed **serially** within `floorplan_to_preview_pages`. So pattern is: **serial-batched** outer loop, **batched-multi-image** per call.

### How the image is delivered

`helper.py:435-442`:

```python
query_parts = list()
for page_number, plan_path in zip(page_batch, plan_paths):
    plan_BGR = cv2.imread(plan_path)
    _, canvas_buffer_array = cv2.imencode(".png", plan_BGR)
    bytes_canvas = canvas_buffer_array.tobytes()
    query_parts.append(Part.from_text(f"PAGE: {page_number}"))
    query_parts.append(Part.from_data(data=bytes_canvas, mime_type="image/png"))
query = Content(role="user", parts=query_parts)
```

→ **Raw PNG bytes inline** (binary, not base64-encoded by app code — `Part.from_data` wraps it; the SDK serializes to base64 on the wire). No GCS URI is passed. Each page becomes a `"PAGE: <n>"` text part followed by an image part.

### The actual `generate_content` call

`helper.py:443-463`:

```python
try:
    if is_cached:
        _, plan_types = phoenix_call(
            lambda feedback_prompt, temperature: vertex_ai_client.generate_content(
                contents=[feedback_prompt, query] if feedback_prompt else [query],
                generation_config={**vertex_ai_generation_config, "temperature": temperature},
            ),
            max_retry=credentials["VertexAI"]["llm"]["max_retry"],
            pydantic_model=ArchitecturalDrawingClassifierResponse,
            verify_field_counts=dict(pages=len(plan_paths))
        )
    else:
        _, plan_types = phoenix_call(
            lambda feedback_prompt, temperature: vertex_ai_client(ARCHITECTURAL_DRAWING_CLASSIFIER).generate_content(
                contents=[feedback_prompt, query] if feedback_prompt else [query],
                generation_config={**vertex_ai_generation_config, "temperature": temperature},
            ),
            max_retry=credentials["VertexAI"]["llm"]["max_retry"],
            pydantic_model=ArchitecturalDrawingClassifierResponse,
            verify_field_counts=dict(pages=len(plan_paths))
        )
except Exception as e:
    logging.warning(f"SYSTEM: Plan Classification has failed: {e}")
    pages = [dict(
        page_number=page_number,
        plan_type=["FLOOR_PLAN"],
        mask_factor=dict(horizontal=0.0, vertical=0.0),
        bounding_box_offsets=[dict(offset_top_left=[0.0, 0.0], offset_bottom_right=[1.0, 1.0], title='', plan_type="FLOOR_PLAN")]
    ) for page_number in range(len(plan_paths))]
    plan_types = dict(pages=pages)
```

Note the **silent fallback**: if Gemini fails after all retries, every page is treated as `FLOOR_PLAN` with the full page as a single bbox.

### Retry / temperature-bump logic (`phoenix_call`, `helper.py:323-356`)

```python
def phoenix_call(generate_content_lambda, max_retry=5, base_delay=1.0, pydantic_model=None, verify_field_counts=None):
    n_iterations = 0
    temperature = 0
    exceptions = list()
    feedback_prompt = ''
    while n_iterations < max_retry:
        try:
            response = generate_content_lambda(feedback_prompt, temperature)
            if pydantic_model:
                json_response = json.loads(response.text.strip("`json").replace("{{", '{').replace("}}", '}'))
                if verify_field_counts:
                    for field, count in verify_field_counts.items():
                        if len(json_response[field]) != count:
                            raise ValueError(f"Predicted {field} count: {len(json_response[field])} does not match with the expected number: {count}")
                response_json_pydantic = pydantic_model(**json_response)
                return response_json_pydantic, json_response
            return response.text
        except (ResourceExhausted, ServiceUnavailable, DeadlineExceeded) as e:
            n_iterations += 1
            if n_iterations >= max_retry:
                raise e
            sleep_time = base_delay * (2 ** (n_iterations - 1)) + random.uniform(0, 0.5)
            sleep(sleep_time)
            logging.warning(f"SYSTEM: {e}: RETRYING ...")
        except Exception as e:
            n_iterations += 1
            if n_iterations >= max_retry:
                raise e
            exceptions.append(e)
            system_feedback = [Part.from_text(FEEDBACK_GENERATOR.format(max_retry=max_retry, exceptions=exceptions))]
            feedback_prompt = Content(role="model", parts=system_feedback)
            temperature = min(0.5 * (n_iterations + 1) / max_retry, 0.5)
            logging.warning(f"SYSTEM: Response Generation/Parsing failed with ERROR: {e}")
            logging.warning(f"SYSTEM: RETRYING with TEMPERATURE: {temperature}")
```

Quota errors → exponential-backoff retry. Validation errors → temperature is raised and an internal feedback prompt (`FEEDBACK_GENERATOR`, `prompts.py:343-349`) is prepended on the next attempt.

### Note on a second classifier prompt
There is also `FLOORPLAN_TO_MULTIPAGE_ELEVATION_MAPPER` (`drywall-takeoff-3d/prompts.py:5-106`), used by `map_floorplan_to_multipage_elevation` (`helper.py:358-410`). This is a **separate** Gemini call invoked from `/floorplan_to_2d` (`main.py:1017`), not from `/floorplan_to_preview`. It groups elevation pages to a parent floor plan. It also classifies pages (same 6 categories) and operates on the full PDF (each page is `Part.from_data(...mime_type="application/pdf")`). It's another LLM-dependent component you may want to replace alongside the classifier.

---

## 4. THE LLM RESPONSE SHAPE

### Pydantic-enforced schema (`drywall-takeoff-3d/prompts.py:285-341`)

```python
class MaskFactor(BaseModel):
    horizontal: float = Field(..., ge=0, le=1)
    vertical: float = Field(..., ge=0, le=1)

class BoundingBoxOffset(BaseModel):
    offset_top_left: List[float]
    offset_bottom_right: List[float]
    title: str
    plan_type: planType
    @field_validator("offset_top_left", "offset_bottom_right")
    @classmethod
    def validate_offsets(cls, v):
        if not isinstance(v, list) or len(v) != 2:
            raise ValueError("Offsets must be [x, y]")
        if not all(isinstance(i, (int, float)) for i in v):
            raise ValueError("Offsets must be numeric")
        if not all(0 <= i <= 1 for i in v):
            raise ValueError("Offsets must be within [0, 1]")
        return v
    @model_validator(mode="after")
    def validate_box_geometry(self):
        x1, y1 = self.offset_top_left
        x2, y2 = self.offset_bottom_right
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box: bottom_right must be greater than top_left")
        return self

class Pages(BaseModel):
    page_number: int
    plan_type: List[planType]
    mask_factor: MaskFactor
    bounding_box_offsets: List[BoundingBoxOffset]
    @field_validator("plan_type")
    @classmethod
    def validate_plan_type_list(cls, v):
        if not v:
            raise ValueError("plan_type must contain at least one value")
        return v
    @model_validator(mode="after")
    def validate_page(self):
        if not self.bounding_box_offsets:
            raise ValueError("bounding_box_offsets must be non-empty")
        titles = [box.title for box in self.bounding_box_offsets]
        if len(titles) != len(set(titles)):
            raise ValueError("Bounding box titles must be unique per page")
        return self

class ArchitecturalDrawingClassifierResponse(BaseModel):
    pages: List[Pages]
```

### Classification label strings (`prompts.py:116-123`)

```python
planType = Literal[
    "FLOOR_PLAN",
    "ROOF_PLAN",
    "ELECTRICAL_PLAN",
    "FOUNDATION_PLAN",
    "ELEVATION_PLAN",
    "NOT_ARCHITECTURAL_PLAN"
]
```

### Bounding box semantics
- Field names: `offset_top_left`, `offset_bottom_right`. Both are `[x, y]` lists of two floats.
- **Coordinate system**: **normalized fractions in [0, 1]**, with origin at the **TOP-LEFT** of the page (`prompts.py:226`: "Origin is TOP-LEFT of the page").
- Aspect: `x2 > x1 and y2 > y1` strictly enforced (`prompts.py:304-309`).
- One page can have multiple bounding boxes (one per drawing).
- Each bbox has its own `plan_type` and a `title` (unique within page; default `FLOOR_PLAN_<id>`).
- Page-level `plan_type` is a `List` (page can have multiple categories), while each bbox has a single `plan_type` string.

### Example response (synthesized from schema; no logged fixture exists in repo)
Concrete example matching the FORMAT template at `prompts.py:260-282`:

```json
{
  "pages": [
    {
      "page_number": 0,
      "plan_type": ["FLOOR_PLAN"],
      "mask_factor": { "horizontal": 0.12, "vertical": 0.08 },
      "bounding_box_offsets": [
        {
          "offset_top_left": [0.04, 0.05],
          "offset_bottom_right": [0.86, 0.90],
          "title": "FIRST FLOOR PLAN",
          "plan_type": "FLOOR_PLAN"
        }
      ]
    }
  ]
}
```

### Response parsing quirk
The model is instructed to use `{{ }}` (double braces) so they survive Python f-string formatting; `phoenix_call` then strips them on read (`helper.py:332`):

```python
json_response = json.loads(response.text.strip("`json").replace("{{", '{').replace("}}", '}'))
```

`.strip("`json")` strips any of the characters in the set `` {`, j, s, o, n} `` from both ends — handles ```` ```json ```` markdown fences. The replacement removes any double braces the model emitted.

### Failure fallback (`helper.py:466-472`)
If the call fails after retries:

```python
pages = [dict(
    page_number=page_number,
    plan_type=["FLOOR_PLAN"],
    mask_factor=dict(horizontal=0.0, vertical=0.0),
    bounding_box_offsets=[dict(offset_top_left=[0.0, 0.0], offset_bottom_right=[1.0, 1.0], title='', plan_type="FLOOR_PLAN")]
) for page_number in range(len(plan_paths))]
```

This is what your ConvNeXt replacement must always be able to produce — at minimum, the failure-fallback shape with full-page bbox.

---

## 5. THE PAYLOAD TO UI

After preview generation, the response from `POST /floorplan_to_preview` is `preview_pages` (a list of per-page dicts) wrapped by `respond_with_UI_payload` (`drywall-takeoff-3d/main.py:973-975`). The list is constructed inside `floorplan_to_preview_pages` (`main.py:620-672`):

```python
for floor_plan_processed_path, page in zip(floor_plan_processed_paths, pages["pages"]):
    metadata_page = dict(page_number=page["page_number"])
    metadata_page["plan_type"] = page["plan_type"]
    metadata_page["mask_factor"] = page["mask_factor"]
    metadata_page["bounding_box_offsets"] = page["bounding_box_offsets"]
    metadata_page["is_floorplan"] = True
    ...
    url = blob.generate_signed_url(
        version="v4",
        expiration=timedelta(minutes=credentials["CloudStorage"]["expiration_in_minutes"]),
        method="GET",
    )
    metadata_page["signed_url_GCS"] = url
    ...
    metadata_page["signed_url_thumbnail_GCS"] = url
    if all(plan_category.upper().find("FLOOR") == -1 for plan_category in page["plan_type"]):
        metadata_page["is_floorplan"] = False
    insert_page(
        plan_id,
        user_id,
        project_id,
        page["page_number"],
        False,
        bigquery_client,
        credentials,
        plan_type=page["plan_type"],
        GCS_URL_page=floorplan_svg_source,
        GCS_URL_page_thumbnail=floorplan_svg_source_thumbnail,
        mask_factor=page["mask_factor"],
        bounding_box_offsets=page["bounding_box_offsets"],
        is_floorplan=metadata_page["is_floorplan"],
    )
    preview_pages.append(metadata_page)
```

So each entry returned to the UI looks like:

```json
{
  "page_number": 0,
  "plan_type": ["FLOOR_PLAN"],
  "mask_factor": { "horizontal": 0.12, "vertical": 0.08 },
  "bounding_box_offsets": [
    {
      "offset_top_left": [0.04, 0.05],
      "offset_bottom_right": [0.86, 0.90],
      "title": "FIRST FLOOR PLAN",
      "plan_type": "FLOOR_PLAN"
    }
  ],
  "is_floorplan": true,
  "signed_url_GCS": "https://storage.googleapis.com/.../scaled_floor_plan_0000.svg?...sig=...",
  "signed_url_thumbnail_GCS": "https://storage.googleapis.com/.../scaled_floor_plan_thumbnail_0000.svg?...sig="
}
```

Required fields (always set): `page_number`, `plan_type`, `mask_factor`, `bounding_box_offsets`, `is_floorplan`, `signed_url_GCS`, `signed_url_thumbnail_GCS`. There are no optional fields in this payload.

`is_floorplan` is **derived**, not from the LLM: it’s `True` iff any of `page["plan_type"]` (a `List[str]`) contains the substring `"FLOOR"` (`main.py:653-654`):

```python
if all(plan_category.upper().find("FLOOR") == -1 for plan_category in page["plan_type"]):
    metadata_page["is_floorplan"] = False
```

The same per-page data (minus signed URLs) is also persisted to BigQuery `drywall_takeoff.pages` via `insert_page` (`drywall-takeoff-3d/helper.py:519-604`) — fields `plan_type` (JSON), `mask_factor` (JSON), `bounding_box_offsets` (JSON), `is_floorplan` (BOOL), `source` (GCS URL of SVG), `thumbnail` (GCS URL of thumbnail SVG).

There is no Pydantic response_model — the payload is built ad-hoc and serialized via `respond_with_UI_payload` (`main.py:61-66`):

```python
def respond_with_UI_payload(payload, status_code=200):
    return JSONResponse(
        content=json.loads(json.dumps(payload)),
        status_code=status_code,
        media_type="application/json",
    )
```

---

## 6. FLOOR PLAN PROCESSING (wall detector path)

### What the UI calls
After preview, the UI calls `POST /floorplan_to_2d` on **drywall-takeoff-3d** with body containing `project_id`, `plan_id`, `user_id`, `pages_metadata` (a list). The handler is at `drywall-takeoff-3d/main.py:978-1117`. `pages_metadata` is **the data the UI got back from `/floorplan_to_preview`** — i.e. each item carries `page_number`, `mask_factor`, `bounding_box_offsets` (the LLM's output, possibly edited by the UI).

For each page, drywall-takeoff-3d submits to the per-page service (`main.py:1046-1058`):

```python
executor.submit(
    floorplan_to_structured_2d,
    CREDENTIALS,
    session,
    id_token,
    project_id,
    plan_id,
    user_id,
    page_number,
    page_metadata["mask_factor"],
    page_metadata["bounding_box_offsets"],
    elevation_pages,
)
```

The wrapper function (`main.py:555-584`) sends a JSON POST to `floorplan-to-structured-2d`:

```python
def floorplan_to_structured_2d(
    credentials,
    session,
    id_token,
    project_id,
    plan_id,
    user_id,
    page_number,
    mask_factor,
    bounding_box_offsets,
    elevation_pages,
):
    headers = {
        "Authorization": f"Bearer {id_token}",
        "Content-Type": "application/json"
    }
    response = session.post(
        f"{credentials["CloudRun"]["APIs"]["floorplan_to_structured_2d"]}/floorplan_to_structured_2d",
        headers=headers,
        json=dict(
            project_id=project_id,
            plan_id=plan_id,
            user_id=user_id,
            page_number=page_number,
            mask_factor=mask_factor,
            bounding_box_offsets=bounding_box_offsets,
            elevation_pages=elevation_pages,
        ),
    )
    return response.raise_for_status()
```

### What floorplan-to-structured-2d receives & does with the bbox
The 2D service unpacks the payload at `floorplan-to-structured-2d/main.py:215-221`:

```python
project_id = parameters.get("project_id") or body.get("project_id")
user_id = parameters.get("user_id") or body.get("user_id")
plan_id = parameters.get("plan_id") or body.get("plan_id")
page_number = parameters.get("page_number") or body.get("page_number")
mask_factor = parameters.get("mask_factor") or body.get("mask_factor")
bounding_box_offsets = parameters.get("bounding_box_offsets") or body.get("bounding_box_offsets")
elevation_pages = parameters.get("elevation_pages") or body.get("elevation_pages")
```

The 2D service then:
1. Re-renders the PDF page at DPI 400 (`floorplan-to-structured-2d/preprocessing.py`) and re-uploads to `gs://.../{page_zfill_4}/floor_plan.png` (`main.py:231-238`).
2. POSTs to wall-detector to get a wall mask. The mask payload to wall-detector contains the `mask_factor` from the LLM and the page number, **not the bounding box**:

`floorplan-to-structured-2d/main.py:73-87`:

```python
response = session.post(
    f"{credentials["CloudRun"]["APIs"]["wall_detector"]}/detect_wall",
    headers=headers,
    json=dict(
        project_id=project_id,
        plan_id=plan_id,
        user_id=user_id,
        page_number=page_number,
        mask=mask
    ),
    timeout=900
)
```

Where `mask` is the `mask_factor` dict `{"horizontal": <float>, "vertical": <float>}` from the LLM classification.

3. Once the wall mask is back, **each bounding box** from the LLM classification is used to **crop / section** the same wall mask. Inside `page_to_structured_2d` (`main.py:104-173`):

```python
wall_segmented_sectioned_path = load_section_from_page(
    wall_segmented_path,
    floor_plan_processed_path,
    bounding_box_offset,
    page_section_number
)
bounding_box_offset_marginalized = apply_pixel_margin_to_bounding_box(bounding_box_offset)
walls_2d, polygons, _, external_contour = floor_plan_modeller_2d.model(
    bounding_box_offset_marginalized,
    image_path=wall_segmented_sectioned_path,
    ...
)
```

`load_section_from_page` (`helper.py:394-423`) — converts the **normalized [0,1] offsets** to **pixel coordinates** using the page's pixel dimensions, with a +/-5% padding on each side, then whites out everything outside that rectangle in the wall mask. This is the **only consumer** of the bbox numbers.

### Origin of the bbox at process time
The `bounding_box_offsets` come from the LLM's earlier `/floorplan_to_preview` output, **echoed back through the UI** in the `pages_metadata` body. They are persisted to BigQuery `drywall_takeoff.pages.bounding_box_offsets` (`drywall-takeoff-3d/helper.py:594`) for retrieval/audit, but the value used at processing time is **the one the UI sends**, not what's read from BigQuery. So the UI is the source of truth at processing time — and the UI presumably allows the user to edit them before kicking off processing.

The wall detector itself **does not see or care about** the bbox; it always processes the full page and masks the right/bottom margin per the `mask_factor`.

---

## 7. AUTHENTICATION & CALL PATTERNS

### Service-to-service auth: signed ID tokens (Cloud Run-style)
Each caller mints an OIDC ID token from a service account JSON, with `target_audience` set to the callee's Cloud Run URL, then passes it as `Authorization: Bearer ...`.

drywall-takeoff-3d → floorplan-to-structured-2d (`drywall-takeoff-3d/helper.py:205-213`):

```python
def load_floorplan_to_structured_2d_ID_token(credentials):
    auth_req = google.auth.transport.requests.Request()
    service_account_credentials = IDTokenCredentials.from_service_account_file(
        credentials["service_drywall_account_key"],
        target_audience=credentials["CloudRun"]["APIs"]["floorplan_to_structured_2d"]
    )
    service_account_credentials.refresh(auth_req)
    id_token = service_account_credentials.token
    return id_token
```

floorplan-to-structured-2d → wall-detector (`floorplan-to-structured-2d/main.py:49-62`):

```python
def load_headers_with_id_token():
    auth_req = google.auth.transport.requests.Request()
    service_account_credentials = IDTokenCredentials.from_service_account_file(
        credentials["service_drywall_account_key"],
        target_audience=credentials["CloudRun"]["APIs"]["wall_detector"]
    )
    service_account_credentials.refresh(auth_req)
    id_token = service_account_credentials.token
    headers = {
        "Authorization": f"Bearer {id_token}",
        "Content-Type": "application/json"
    }
    return headers
```

### GCP API auth
- All three services point `GOOGLE_APPLICATION_CREDENTIALS` to a JSON SA key:
  - drywall-takeoff-3d & floorplan-to-structured-2d: `prj-fbm-drywall-dev-397b5755cf2f.json` (`sa-drywall-api-dev@prj-fbm-drywall-dev.iam.gserviceaccount.com`) — *this is the JSON file committed in the repo at `floorplan-to-structured-2d/prj-fbm-drywall-dev-397b5755cf2f.json`*.
  - wall-detector: uses metadata-server / ADC because `service_account_key: ""` in `gcp.yaml` (per `git log` commit message `b1a4c14`); `wall-detector/config/gcp.yaml:1` shows `service_compute_account_key: /tmp/prj-fbm-drywall-dev-ee657d61c363.json`. *Flag — ambiguity*: the working-tree wall-detector `gcp.yaml` does NOT include the `service_account_key` key referenced in commit b1a4c14, so `wall-detector/main.py:54` will `KeyError` unless the gcp.yaml is patched at build time; this is consistent with the in-flight fix branch.
- BigQuery client uses a different SA: `460679066182-compute@developer.gserviceaccount.com` (`prj-fbm-drywall-dev-ee657d61c363.json`), loaded via `bigquery.Client.from_service_account_json(...)` in `helper.py:44-46` / `helper.py:173-175`.
- All BigQuery jobs use **customer-managed KMS encryption** (`drywall-takeoff-3d/helper.py:48-56`): `projects/prj-fbm-drywall-dev/locations/us/keyRings/prj-fbm-drywall-dev-us-key-ring/cryptoKeys/prj-fbm-drywall-dev-us-key`.
- Pub/Sub clients use the compute SA (`gcp.yaml:46-47`, `floorplan-to-structured-2d/gcp.yaml:56-57`).
- Vertex AI uses the drywall SA — `helper.py:270-271` opens the SA JSON only to extract `project_id`; the actual ADC for the API call comes from `GOOGLE_APPLICATION_CREDENTIALS` (set by `load_gcp_credentials` in `main.py:696-702`).

### LLM call mode
**Synchronous, blocking** — `vertex_ai_client.generate_content(...)` is a sync call. The orchestrator blocks the HTTP request for the full duration (`helper.py:446-449`, `helper.py:443-463`). For `/floorplan_to_preview`, this means the whole preview generation runs inside the request (`drywall-takeoff-3d/main.py:963-975`); no background job/task queue.

The fan-out to per-page 2D builds (`/floorplan_to_2d`) is also synchronous request-blocking, but the orchestrator uses `ThreadPoolExecutor(max_workers=20)` (`main.py:1030`) and then polls Pub/Sub messages from `floorplan_extraction_in_progress-sub` until all submitted pages have published their completion notification, with a 2-hour ceiling (`main.py:1060`, timeout=7200s).

### Retries / timeouts (consolidated)
- Vertex AI: `max_retry=5` with exponential backoff + temperature ramp; defined in `phoenix_call` (`helper.py:323-356`).
- HTTP between services: `requests.Session` with `HTTPAdapter(pool_connections=N+1, pool_maxsize=N+1)`. `floorplan-to-structured-2d/main.py:64-99` retries POST to wall-detector up to 5 times on `ConnectionError`/`ReadTimeout`/`ChunkedEncodingError` with `sleep(min(60, 2**index))`; HTTP timeout is **900 s**.
- Wall mask download retry: 5 attempts with 20s sleep (`floorplan-to-structured-2d/main.py:89-93`).
- Pub/Sub pull: 10s timeout (`drywall-takeoff-3d/config/gcp.yaml:49`).

---

## 8. DEPLOYMENT CONFIG

### Common values (from `drywall-takeoff-3d/config/gcp.yaml`, `floorplan-to-structured-2d/gcp.yaml`, `wall-detector/config/gcp.yaml`)
- **GCP project**: `prj-fbm-drywall-dev` (`floorplan-to-structured-2d/prj-fbm-drywall-dev-397b5755cf2f.json:3`)
- **Project number**: `460679066182` (`prj-fbm-drywall-dev-ee657d61c363.json:6`)
- **Region**: `us-central1` (all Cloud Run URLs are `*.us-central1.run.app`; this matches the GitHub workflow which uses `vars.REGION`)
- **GCS bucket**: `drywall-takeoff-artifacts-dev`
- **BigQuery dataset**: `drywall_takeoff` (tables: `projects`, `plans`, `pages`, `models`, `sku`, `model_revisions_2d`, `model_revisions_3d`)
- **Pub/Sub topic**: `projects/prj-fbm-drywall-dev/topics/floorplan_extraction_in_progress` with subscription `floorplan_extraction_in_progress-sub`
- **CORS origins**: `http://localhost:5172`, `http://localhost:5173`, `https://prj-fbm-drywall-dev.web.app`
- **KMS key**: `projects/prj-fbm-drywall-dev/locations/us/keyRings/prj-fbm-drywall-dev-us-key-ring/cryptoKeys/prj-fbm-drywall-dev-us-key`

### Cloud Run service URLs
- drywall-takeoff-3d: `https://drywall-takeoff-3d-fbm-460679066182.us-central1.run.app` (deploy command `gcloud run deploy drywall-takeoff-3d-fbm` in `.github/workflows/drywall_takeoff_3d.yml`)
- floorplan-to-structured-2d: `https://floorplan-to-structured-2d-fbm-460679066182.us-central1.run.app` (`drywall-takeoff-3d/config/gcp.yaml:68`)
- wall-detector: `https://wall-detector-460679066182.us-central1.run.app` (`floorplan-to-structured-2d/gcp.yaml:65`); the GitHub Actions workflow deploys it under name `drywall-wall-detector`, **which conflicts with the URL pattern actually configured**. Flag — ambiguity: the URL referenced by the 2D service implies a Cloud Run service named `wall-detector`, but the workflow names it `drywall-wall-detector`. Either the 2D service config is stale, or the wall-detector is deployed twice / under both names.

### Deployment artifacts
The repo contains:
- `.github/workflows/drywall_takeoff_3d.yml` (in the fix branch, **not** on `main` HEAD currently checked out — see git status). This single workflow:
  - Builds and deploys **drywall-takeoff-3d** as Cloud Run service `drywall-takeoff-3d-fbm`: `--cpu 8 --memory 32Gi --min-instances 20 --max-instances 100 --concurrency 5 --timeout 1800 --ingress internal-and-cloud-load-balancing --vpc-egress private-ranges-only --allow-unauthenticated` with a VPC connector.
  - Builds and deploys **wall-detector** as Cloud Run service `drywall-wall-detector`: `--cpu 2 --memory 4Gi --min-instances 20 --max-instances 100 --concurrency 5 --timeout 300`. *Note this contradicts the `service.yaml` (see below) which has GPU + memory 16Gi.*
  - The same workflow does NOT deploy `floorplan-to-structured-2d`. **NOT FOUND**: deployment definition for the 2D service (no workflow, no service.yaml, no cloudbuild.yaml).
- `wall-detector/service.yaml` exists on branch `fix/wall-detector-gcs-model-loading` (not on `main`). Content (full):

```yaml
apiVersion: serving.knative.dev/v1
kind: Service
metadata:
  name: wall-detector
  annotations:
    run.googleapis.com/launch-stage: BETA
    run.googleapis.com/ingress: internal-and-cloud-load-balancing
spec:
  template:
    metadata:
      annotations:
        run.googleapis.com/execution-environment: gen2
        run.googleapis.com/gpu-zonal-redundancy-disabled: 'true'
        run.googleapis.com/cpu-throttling: 'false'
        run.googleapis.com/startup-cpu-boost: 'true'
        autoscaling.knative.dev/maxScale: '3'
        autoscaling.knative.dev/minScale: '1'
    spec:
      containerConcurrency: 1
      timeoutSeconds: 600
      containers:
      - image: gcr.io/prj-fbm-drywall-dev/wall-detector:gcs-mount-v1
        ports:
        - name: http1
          containerPort: 8080
        resources:
          limits:
            memory: 16Gi
            nvidia.com/gpu: '1'
            cpu: '4'
        startupProbe:
          tcpSocket:
            port: 8080
          initialDelaySeconds: 0
          periodSeconds: 10
          failureThreshold: 60
          timeoutSeconds: 1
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
            bucketName: prj-fbm-drywall-dev_cloudbuild
            mountOptions: "only-dir=models"
```

Key facts: GPU = 1 (NVIDIA, model unspecified — Cloud Run GPU = L4 in `us-central1`); memory 16 Gi; `containerConcurrency: 1`; **GCS Fuse volume mount** of `gs://prj-fbm-drywall-dev_cloudbuild/models` to `/models` (this is where `WallDetector(stable_diffusion_ckpt="/models/CompVis/stable-diffusion-v1-4")` reads SD-1.4 weights from, `wall_detector.py:14`); max scale 3, min scale 1. Service is named simply `wall-detector` (not `drywall-wall-detector`).

### Dockerfiles
- `drywall-takeoff-3d/Dockerfile` — Python 3.12-slim, adds `poppler-utils` (for pdf2image), `libgl1`, `libglib2.0-0`. CMD: `uvicorn main:app --host 0.0.0.0 --port 8080`.
- `floorplan-to-structured-2d/Dockerfile` — identical structure to drywall-takeoff-3d.
- `wall-detector/Dockerfile` — Python 3.12-slim, no poppler/cv libs (it doesn't render PDFs). Has a build-time `snapshot_download` of CompVis/stable-diffusion-v1-4 to `/models/...`; CMD: `uvicorn main:app --host 0.0.0.0 --port 8080 --workers 1 --log-level info`. Branch `fix/wall-detector-gcs-model-loading` switches this from baked-in to a GCS Fuse mount.

### Service accounts
- API SA (drywall-takeoff-3d, floorplan-to-structured-2d): `sa-drywall-api-dev@prj-fbm-drywall-dev.iam.gserviceaccount.com` — referenced as `service_drywall_account_key` in gcp.yaml.
- Compute SA (BigQuery, Pub/Sub): `460679066182-compute@developer.gserviceaccount.com` — referenced as `service_compute_account_key`.
- Cloud Run runtime SA: parameterised via the GitHub workflow’s `GCP_SERVICE_ACCOUNT_DEV` / `GCP_SERVICE_ACCOUNT_PROD` variables — **NOT FOUND** in repo (defined only in GitHub Actions vars/secrets).
- `wall-detector` runs with the compute SA mounted to `/tmp/prj-fbm-drywall-dev-ee657d61c363.json` (per `wall-detector/config/gcp.yaml:1`, populated from Secret Manager `projects/460679066182/secrets/service_compute_account_key/versions/latest` at `gcp.yaml:4`). But the `main.py:54` code only references key `service_account_key`, which is `""` per commit b1a4c14, so the runtime auth uses ADC (Cloud Run's attached SA).

### Summary table

| Service | URL | Cloud Run name | CPU/Mem | GPU | Min/Max | Concurrency | Timeout |
|---|---|---|---|---|---|---|---|
| drywall-takeoff-3d | `...drywall-takeoff-3d-fbm...` | `drywall-takeoff-3d-fbm` | 8/32Gi | none | 20/100 | 5 | 1800s |
| floorplan-to-structured-2d | `...floorplan-to-structured-2d-fbm...` | NOT FOUND (no deploy yaml) | NOT FOUND | none | NOT FOUND | NOT FOUND | NOT FOUND |
| wall-detector | `...wall-detector...` | `wall-detector` (per service.yaml) / `drywall-wall-detector` (per gh workflow) | 4/16Gi (service.yaml) or 2/4Gi (workflow) | 1× (service.yaml only) | 1/3 (service.yaml) or 20/100 (workflow) | 1 (service.yaml) or 5 (workflow) | 600s (service.yaml) or 300s (workflow) |

The contradiction between `service.yaml` and the GH workflow for wall-detector is unresolved in the repo.

---

## KEY FINDINGS FOR YOUR REPLACEMENT PROJECT

1. **The LLM classifier is only invoked at one site**: `drywall-takeoff-3d/helper.py:420-474` (function `classify_plan`), called from `floorplan_to_pages` (`helper.py:476-492`), called from `floorplan_to_preview_pages` (`main.py:587-672`), called from `POST /floorplan_to_preview` (`main.py:930-975`).

2. **Replacement contract**: Whatever replaces Gemini must return a dict matching the `ArchitecturalDrawingClassifierResponse` Pydantic schema (`drywall-takeoff-3d/prompts.py:332-341`). The downstream code (BigQuery insert, UI payload, 2D service `bounding_box_offsets` consumer) reads:
   - `pages[].page_number: int`
   - `pages[].plan_type: List[str]` — values from the 6-label set
   - `pages[].mask_factor.{horizontal,vertical}: float in [0,1]`
   - `pages[].bounding_box_offsets[].{offset_top_left, offset_bottom_right}: [x,y] floats in [0,1]`, **top-left origin, normalized**
   - `pages[].bounding_box_offsets[].title: str` (unique per page)
   - `pages[].bounding_box_offsets[].plan_type: str`

3. **A ConvNeXt-only classifier won't directly cover everything Gemini does today** — Gemini also returns: (a) `mask_factor` (the right/bottom margin to white out before wall detection — used in wall-detector mask payload), (b) per-drawing bounding boxes when there are multiple drawings per page, (c) drawing titles. If your in-house model is single-label image classification (just plan_type), you'll need a separate detector or fallback for `mask_factor` and `bounding_box_offsets`. The existing failure-fallback (`helper.py:466-472`) uses full-page bbox + zero mask_factor, which is a viable Phase-1 contract.

4. **Second LLM dependency**: `FLOORPLAN_TO_MULTIPAGE_ELEVATION_MAPPER` (`drywall-takeoff-3d/prompts.py:5-106`, called from `helper.py:358-410` in `/floorplan_to_2d`). This groups elevation pages to floor plans and does its own classification. Not strictly required for the basic page-classification replacement but worth noting — if you replace Gemini wholesale, this also needs an answer.

5. **The 2D service has 4 more Gemini calls** (`floorplan-to-structured-2d/modeller_2d.py:67-100`): drywall predictor (CA), scale & ceiling height detector, wall rectifier, shape rectifier. These are far heavier prompts (`floorplan-to-structured-2d/prompts/prompts.py`). They are NOT involved in the page-classification step you're replacing, but they do explain why the 2D service still needs Vertex AI access even after a classifier swap.

6. **No async/event-driven layer at the classifier site**. The HTTP request to `/floorplan_to_preview` blocks until Gemini returns. Replacing Gemini with a local ConvNeXt model will reduce request latency (no network round-trip / cache-lookup) but won't change the overall request flow.

7. **`mask_factor` is the only Gemini output flowing into `wall-detector`** (`floorplan-to-structured-2d/main.py:84`); bbox offsets are NOT sent to wall-detector — they are only used afterwards to crop the wall mask (`floorplan-to-structured-2d/helper.py:394-423`).

Relevant files (absolute):

- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\drywall-takeoff-3d\main.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\drywall-takeoff-3d\helper.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\drywall-takeoff-3d\prompts.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\drywall-takeoff-3d\preprocessing.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\drywall-takeoff-3d\config\gcp.yaml`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\drywall-takeoff-3d\Dockerfile`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\floorplan-to-structured-2d\main.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\floorplan-to-structured-2d\helper.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\floorplan-to-structured-2d\modeller_2d.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\floorplan-to-structured-2d\preprocessing.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\floorplan-to-structured-2d\prompts\prompts.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\floorplan-to-structured-2d\gcp.yaml`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\floorplan-to-structured-2d\Dockerfile`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\wall-detector\main.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\wall-detector\wall_detector.py`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\wall-detector\config\gcp.yaml`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\wall-detector\config\hyperparameters.yaml`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\wall-detector\Dockerfile`
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\.github\workflows\drywall_takeoff_3d.yml` (on branch `fix/wall-detector-gcs-model-loading`; not on `main`)
- `C:\Users\RaviKant.LNU\OneDrive - Brillio\MyWork\DRYWALL-Take-Off\fbm-drywall-takeoff-backend\wall-detector\service.yaml` (on branch `fix/wall-detector-gcs-model-loading`; not on `main`)

---

agentId: aea8437c672ff2429 (use SendMessage with to: 'aea8437c672ff2429' to continue this agent)
<usage>total_tokens: 182352
tool_uses: 72
duration_ms: 661668</usage>