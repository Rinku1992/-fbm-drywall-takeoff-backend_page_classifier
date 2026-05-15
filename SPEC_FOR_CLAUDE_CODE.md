# SPEC_FOR_CLAUDE_CODE.md

**Repo:** `fbm-drywall-takeoff-backend`
**Service touched:** `drywall-takeoff-3d` only
**Branch:** create a new feature branch (e.g. `feat/inhouse-page-classifier`); do NOT push to main.

## Purpose

Replace the Vertex AI Gemini classification call in `drywall-takeoff-3d` with a call to the in-house `drywall-page-classifier` Cloud Run service. Defer Gemini bbox/mask extraction to `/floorplan_to_2d`, called only for user-selected pages.

Both changes are independently gated by env vars so the change is reversible without redeploy of code (only re-deploy of revision with different env).

## Non-goals (do NOT change in this patch)

- Do **not** modify `drywall-takeoff-3d/helper.py:map_floorplan_to_multipage_elevation` (lines 358–410) or its call site at `main.py:1017`. It does its own Gemini classification; that is Phase 2.
- Do **not** modify `floorplan_to_structured_2d` helper (`main.py:555–584`) or any downstream service (`floorplan-to-structured-2d`, `wall-detector`).
- Do **not** modify the BigQuery MERGE statement in `helper.py:insert_page` (lines 519–604). Column list and types stay the same.
- Do **not** modify the SVG generation / upload / signed URL block inside `floorplan_to_preview_pages` (lines 619–642). That's a separate phase.
- Do **not** remove or alter the existing `ARCHITECTURAL_DRAWING_CLASSIFIER` prompt or `ArchitecturalDrawingClassifierResponse` schema in `prompts.py` (lines 188–283 and 285–341). They remain in use by the fallback path.
- Do **not** change the `is_floorplan` derivation at `main.py:651`. Verified correct for all 6 new classifier classes.

## External verification required BEFORE applying this patch

**V1.** Confirm in BigQuery console that the `drywall_takeoff.pages` columns `mask_factor`, `bounding_box_offsets`, and `plan_type` (all JSON type) are NULLABLE. The existing fallback at `helper.py:466–470` writes empty `dict()` for all three, which is strong evidence they are nullable — but verify directly. If any column is REQUIRED and rejects empty JSON, stop and re-spec.

**V2.** Confirm the URL for the deployed classifier service. Placeholder used in this spec: `https://drywall-page-classifier-460679066182.us-central1.run.app`. Replace before applying.

---

## Feature flags (declare in `drywall-takeoff-3d/config/gcp.yaml` or via Cloud Run env)

Two independent flags, each with explicit default:

| Flag                          | Default  | Effect when `true`                                                                                              | Effect when `false`                                                                                       |
|-------------------------------|----------|------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| `USE_INHOUSE_CLASSIFIER`      | `true`   | `classify_plan` calls in-house service for page classification; falls back to Gemini if service errors.          | `classify_plan` uses the existing Gemini path verbatim (current production behavior).                       |
| `DEFER_BBOX_TO_2D_ENDPOINT`   | `false`  | `/floorplan_to_2d` will call new `BBOX_AND_MASK_EXTRACTOR` Gemini prompt for any page in `pages_metadata` that does not already carry `mask_factor`/`bounding_box_offsets`. | `/floorplan_to_2d` reads `mask_factor` and `bounding_box_offsets` directly from `pages_metadata` (current behavior). |

**Read flags in code via:** `os.getenv("USE_INHOUSE_CLASSIFIER", "true").lower() == "true"` and `os.getenv("DEFER_BBOX_TO_2D_ENDPOINT", "false").lower() == "true"`.

**Initial rollout:**
1. Deploy code with BOTH flags set to their off positions: `USE_INHOUSE_CLASSIFIER=false`, `DEFER_BBOX_TO_2D_ENDPOINT=false`. This is the current production behavior — verifies the code change is a no-op when both flags are off.
2. Coordinate with the UI team; flip BOTH flags to `true` SIMULTANEOUSLY (`USE_INHOUSE_CLASSIFIER=true`, `DEFER_BBOX_TO_2D_ENDPOINT=true`) only after the UI ships a version that no longer relies on `mask_factor`/`bounding_box_offsets` from the preview response.

**Why the two flags must move together** — the in-house classifier returns empty `mask_factor=dict()` and `bounding_box_offsets=list()`. A middle state (`USE_INHOUSE_CLASSIFIER=true` + `DEFER_BBOX_TO_2D_ENDPOINT=false`) would propagate those empties through the UI → `/floorplan_to_2d` → `floorplan-to-structured-2d`, which returns SUCCESS with zero walls when `bounding_box_offsets` is empty (verified in service-2 `main.py`). That produces silent zero-wall failures with no error signal. Flipping both flags together skips that hazardous middle state.

---

## Change 1 — Add classifier auth helper and config

### 1.1 `drywall-takeoff-3d/config/gcp.yaml`

Add under `CloudRun.APIs`:

```yaml
CloudRun:
  APIs:
    # ... existing entries ...
    page_classifier: https://drywall-page-classifier-460679066182.us-central1.run.app
```

### 1.2 `drywall-takeoff-3d/helper.py`

Add a new helper near `load_floorplan_to_structured_2d_ID_token` (lines 205–213 in the existing file). Mirror that helper's pattern exactly — same imports, same auth flow, only the target URL differs.

```python
def load_page_classifier_ID_token(credentials):
    """
    Fetch a fresh OIDC ID token for invoking the in-house page classifier
    Cloud Run service. Mirrors load_floorplan_to_structured_2d_ID_token.
    """
    auth_req = google.auth.transport.requests.Request()
    target_audience = credentials["CloudRun"]["APIs"]["page_classifier"]
    id_token = google.oauth2.id_token.fetch_id_token(auth_req, target_audience)
    return id_token
```

Export it from `helper.py` (no special action needed if `main.py` imports directly by name).

### 1.3 Validation

After 1.1–1.3:

```bash
cd drywall-takeoff-3d
python -c "from helper import load_page_classifier_ID_token; print('OK')"
```

Should print `OK`. No actual network call yet.

---

## Change 2 — Rewrite `classify_plan` in `helper.py` (lines 420–474)

Replace the existing body entirely. New behavior:

- If `USE_INHOUSE_CLASSIFIER=true`: POST batch to the in-house service, parse response, map to existing dict shape. On any failure → Gemini fallback (existing code).
- If `USE_INHOUSE_CLASSIFIER=false`: use Gemini path verbatim (existing code).

### 2.1 Imports needed at top of `helper.py` (add if not present)

```python
import os
import requests
import time
```

(`requests` is almost certainly already imported. `time` likely too. Add `os` if missing.)

### 2.2 New `classify_plan` body

```python
def classify_plan(
    credentials,
    client_ip_address,
    plan_paths,
    page_batch,
    vertex_ai_client=None,
    vertex_ai_generation_config=None,
    is_cached=None
):
    """
    Classify each page in `plan_paths` (paths to PNG-rendered pages).
    Returns a dict shaped:
        {"pages": [{"page_number": int, "plan_type": [str], "mask_factor": dict,
                    "bounding_box_offsets": [dict]}, ...]}

    Behavior is gated by USE_INHOUSE_CLASSIFIER (default "true").

    MONITORING: search drywall-takeoff-3d service logs for "CLASSIFIER:" to
    track success, failure, demotion, and throughput.
    """
    use_inhouse = os.getenv("USE_INHOUSE_CLASSIFIER", "true").lower() == "true"

    if use_inhouse:
        try:
            return _classify_plan_inhouse(credentials, plan_paths, page_batch)
        except Exception as e:
            logging.warning(f"CLASSIFIER: service failed, falling back to Gemini: {e}")
            t0 = time.time()
            result = _classify_plan_gemini(
                credentials, client_ip_address, plan_paths, page_batch,
                vertex_ai_client, vertex_ai_generation_config, is_cached,
            )
            logging.warning(
                f"CLASSIFIER: fallback batch_size={len(plan_paths)} "
                f"elapsed={time.time() - t0:.2f}s"
            )
            return result

    # Flag off — use Gemini path directly
    return _classify_plan_gemini(
        credentials, client_ip_address, plan_paths, page_batch,
        vertex_ai_client, vertex_ai_generation_config, is_cached,
    )
```

### 2.3 New `_classify_plan_inhouse` helper

Place immediately above the new `classify_plan` (or wherever import order allows). Verbatim:

```python
def _classify_plan_inhouse(credentials, plan_paths, page_batch):
    """
    POST one batch (1-10 pages) to drywall-page-classifier and translate the
    response into the dict shape the rest of the pipeline expects.

    The in-house service does NOT produce mask_factor or bounding_box_offsets.
    Those are returned as empty defaults here; they are filled in later inside
    /floorplan_to_2d (when DEFER_BBOX_TO_2D_ENDPOINT=true) or carried straight
    through from page_metadata supplied by the UI (when the flag is false and
    the UI provides them — phase-1a behavior).
    """
    url = credentials["CloudRun"]["APIs"]["page_classifier"].rstrip("/") + "/classify_pages"
    id_token = load_page_classifier_ID_token(credentials)
    headers = {"Authorization": f"Bearer {id_token}"}

    metadata = {"page_numbers": list(page_batch)}
    files = []
    open_handles = []
    try:
        # Order of `files` must match order of page_numbers in metadata.
        for path in plan_paths:
            fh = open(path, "rb")
            open_handles.append(fh)
            files.append(("images", (os.path.basename(path), fh, "image/png")))
        files.append(("metadata", (None, json.dumps(metadata), "application/json")))

        t0 = time.time()
        response = requests.post(url, headers=headers, files=files, timeout=120)
        response.raise_for_status()
        payload = response.json()
        elapsed = time.time() - t0
    finally:
        for fh in open_handles:
            try:
                fh.close()
            except Exception:
                pass

    inference_time = payload.get("inference_time_seconds", 0.0)
    demoted_count = sum(1 for p in payload.get("pages", []) if p.get("threshold_demoted"))
    logging.info(
        f"CLASSIFIER: batch_size={len(plan_paths)} elapsed={elapsed:.2f}s "
        f"inference={inference_time:.2f}s demoted={demoted_count}"
    )

    pages_out = []
    for page in payload.get("pages", []):
        if page.get("threshold_demoted"):
            logging.info(
                f"CLASSIFIER: page={page['page_number']} demoted "
                f"from {page['model_prediction']} to {page['plan_type']} "
                f"(conf={page['confidence']:.3f})"
            )
        pages_out.append(dict(
            page_number=page["page_number"],
            # Wrap single plan_type string in a 1-element list to match the
            # existing consumer at main.py:651 which iterates page["plan_type"].
            plan_type=[page["plan_type"]],
            # In-house service does not produce these; pass empty defaults.
            # insert_page() at helper.py:519 accepts empty dicts (its defaults).
            mask_factor=dict(),
            bounding_box_offsets=list(),
        ))
    return dict(pages=pages_out)
```

**Note on the empty `bounding_box_offsets` list:** the existing Pydantic schema (`Pages.bounding_box_offsets`) requires non-empty, but that validator only fires when Gemini parses responses through `ArchitecturalDrawingClassifierResponse` — the in-house path does NOT go through that schema, so the empty list is fine. The downstream consumer at `main.py:644–646` only writes it to BigQuery JSON; no iteration that requires non-empty.

### 2.4 New `_classify_plan_gemini` helper — verbatim move of existing body

Take the **existing** `classify_plan` body (lines 420–474, the verbatim code already in your investigation) and rename it `_classify_plan_gemini`. The signature is identical except no functional change inside. This preserves the Gemini path as the fallback and as the flag-off path. Verbatim:

```python
def _classify_plan_gemini(
    credentials,
    client_ip_address,
    plan_paths,
    page_batch,
    vertex_ai_client=None,
    vertex_ai_generation_config=None,
    is_cached=None,
):
    """
    Original Gemini classification path. Used when USE_INHOUSE_CLASSIFIER=false
    or as the fallback when the in-house service errors.
    """
    if not vertex_ai_client:
        vertex_ai_client, vertex_ai_generation_config, is_cached = load_vertex_ai_client(
            credentials,
            client_ip_address,
            prompts=[ARCHITECTURAL_DRAWING_CLASSIFIER]
        )
    query_parts = list()
    for page_number, plan_path in zip(page_batch, plan_paths):
        plan_BGR = cv2.imread(plan_path)
        _, canvas_buffer_array = cv2.imencode(".png", plan_BGR)
        bytes_canvas = canvas_buffer_array.tobytes()
        query_parts.append(Part.from_text(f"PAGE: {page_number}"))
        query_parts.append(Part.from_data(data=bytes_canvas, mime_type="image/png"))
    query = Content(role="user", parts=query_parts)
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
                lambda feedback_prompt, temperature:
                vertex_ai_client(ARCHITECTURAL_DRAWING_CLASSIFIER).generate_content(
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
            bounding_box_offsets=[dict(offset_top_left=[0.0, 0.0], offset_bottom_right=[1.0, 1.0],
title='', plan_type="FLOOR_PLAN")]
        ) for page_number in range(len(plan_paths))]
        plan_types = dict(pages=pages)

    return plan_types
```

(That is the **existing** code, function renamed. Do not introduce other changes.)

### 2.5 Validation

```bash
# 1. Syntax/imports
python -c "from helper import classify_plan, _classify_plan_inhouse, _classify_plan_gemini; print('OK')"

# 2. Flag-off behavior: set USE_INHOUSE_CLASSIFIER=false and run a /floorplan_to_preview
#    request locally or in dev. Should match production behavior exactly.

# 3. Flag-on with mock service unreachable: temporarily point page_classifier URL
#    to a non-existent endpoint, send /floorplan_to_preview. Expect log line:
#    "CLASSIFIER: service failed, falling back to Gemini: ..."
#    followed by "CLASSIFIER: fallback batch_size=... elapsed=...s"
#    Preview should still complete via Gemini.
```

---

## Change 3 — Add throughput summary log to `floorplan_to_preview_pages` (main.py:587–672)

The function as it stands does NOT need refactoring. Add only:

### 3.1 At the start of the function body, right after `preview_pages = list()` (line 605 area), add:

```python
classifier_t0 = time.time()
total_pages = n_pages
```

### 3.2 At the very end of the function, right before `return preview_pages`, add:

```python
classifier_elapsed = time.time() - classifier_t0
if total_pages > 0:
    logging.info(
        f"CLASSIFIER: total pages={total_pages} "
        f"elapsed={classifier_elapsed:.2f}s "
        f"avg_per_page={classifier_elapsed / total_pages * 1000:.0f}ms"
    )
```

Ensure `import time` is present at the top of `main.py` (almost certainly already).

This timer covers the full preview generation (including SVG work), not classification in isolation — that's intentional. The per-batch `CLASSIFIER:` log inside `_classify_plan_inhouse` covers classification-only throughput. Both signals together let you isolate SVG latency vs classifier latency.

### 3.3 Optional cleanup (do NOT do this in Phase 1a)

The `load_vertex_ai_client(...)` block at lines 599–603 of `floorplan_to_preview_pages` is still needed when `USE_INHOUSE_CLASSIFIER=false` (the fallback Gemini path uses it) or when classifier fails (fallback path uses a fresh client if `vertex_ai_client` is None). Leave it. Removing it is Phase 2 cleanup after the flag is permanently on.

### 3.4 Validation

```bash
python -c "import main; print('OK')"
# Then trigger a /floorplan_to_preview and grep logs:
#   gcloud logging read 'resource.type=cloud_run_revision AND
#     resource.labels.service_name=drywall-takeoff-3d AND
#     textPayload=~"CLASSIFIER:"' --limit=20
```

---

## Change 4 — Add `BBOX_AND_MASK_EXTRACTOR` prompt and `BboxAndMaskResponse` schema to `prompts.py`

Append to the end of `prompts.py`. Do NOT modify the existing `ARCHITECTURAL_DRAWING_CLASSIFIER` string or `ArchitecturalDrawingClassifierResponse`/`MaskFactor`/`BoundingBoxOffset`/`Pages` classes (lines 188–341) — they remain in use by the Gemini fallback path.

### 4.1 New prompt (verbatim)

```python
BBOX_AND_MASK_EXTRACTOR = """
    You are an expert architectural drawing region extractor.

    PROVIDED:
        A LIST of pages extracted from an architectural construction plan project document.
        Each page is provided in PNG format and is associated with a unique `page_number`.

    TASK:
        For EACH page independently, extract:
            - The mask factor (horizontal and vertical metadata strip fractions).
            - The bounding box offsets of every architectural drawing on the page,
              with a title and a per-drawing plan_type for each box.

        Page-level classification is NOT required here — assume each provided page
        already contains architectural content.

    INSTRUCTIONS:
        - Process EACH page independently. Do NOT mix information across pages.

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
            - Allowed values: FLOOR_PLAN, ROOF_PLAN, ELECTRICAL_PLAN, FOUNDATION_PLAN, ELEVATION_PLAN, NOT_ARCHITECTURAL_PLAN.

        GENERAL RULES:
            - Base decisions ONLY on visible evidence.
            - Do NOT hallucinate.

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
"""
```

**What changed from the original `ARCHITECTURAL_DRAWING_CLASSIFIER`:**

1. Opening "expert architectural drawing classifier" → "expert architectural drawing region extractor".
2. Removed the page-level six-bullet category list under TASK.
3. Removed the page-level `plan_type` instruction block and its FORMAT entry.
4. Removed `Process EACH page independently` sub-bullets about choosing one or more categories per page and using architectural conventions for the page-level decision (those instructions only made sense for page-level classification).
5. Added explicit statement: "Page-level classification is NOT required here — assume each provided page already contains architectural content."
6. Added the explicit allowed-values list under PLAN TYPE PER DRAWING (so the per-box constraint is preserved even without the page-level list above it).
7. Removed the page-level `plan_type` array from the FORMAT example.

**What is kept verbatim:**

- All MASK FACTOR instructions (every line).
- All MULTIPLE DRAWINGS PER PAGE instructions (every line, including the per-box `plan_type` line "Identify the plan category for each of the identified plans").
- All TITLES instructions (including the `FLOOR_PLAN_<unique_id>` fallback).
- The output JSON structure for `mask_factor` and `bounding_box_offsets` entries.

### 4.2 New Pydantic schema

```python
class BboxAndMaskPage(BaseModel):
    page_number: int
    mask_factor: MaskFactor
    bounding_box_offsets: List[BoundingBoxOffset]

    @model_validator(mode="after")
    def validate_page(self):
        if not self.bounding_box_offsets:
            raise ValueError("bounding_box_offsets must be non-empty")
        titles = [box.title for box in self.bounding_box_offsets]
        if len(titles) != len(set(titles)):
            raise ValueError("Bounding box titles must be unique per page")
        return self


class BboxAndMaskResponse(BaseModel):
    pages: List[BboxAndMaskPage]

    @model_validator(mode="after")
    def validate_pages(self):
        if not self.pages:
            raise ValueError("At least one page must be present")
        page_numbers = [p.page_number for p in self.pages]
        if len(page_numbers) != len(set(page_numbers)):
            raise ValueError("Duplicate page_number detected")
        return self
```

This reuses the existing `MaskFactor` and `BoundingBoxOffset` classes from `prompts.py` (lines 285–341). No duplication.

**Differences vs `Pages` / `ArchitecturalDrawingClassifierResponse`:**

- `BboxAndMaskPage` has no `plan_type: List[planType]` field (and no `validate_plan_type_list` validator).
- `BoundingBoxOffset` itself is unchanged — still carries its own `plan_type: planType`.
- All other structure preserved.

### 4.3 Validation

```bash
cd drywall-takeoff-3d
python -c "from prompts import BBOX_AND_MASK_EXTRACTOR, BboxAndMaskResponse, BboxAndMaskPage; print('OK')"
# Roundtrip a sample payload:
python -c "
from prompts import BboxAndMaskResponse
sample = {'pages': [{'page_number': 0, 'mask_factor': {'horizontal': 0.1, 'vertical': 0.05},
  'bounding_box_offsets': [{'offset_top_left': [0.0, 0.0], 'offset_bottom_right': [0.9, 0.9],
                            'title': 'A1', 'plan_type': 'FLOOR_PLAN'}]}]}
print(BboxAndMaskResponse(**sample))
"
```

---

## Change 5 — Add `_extract_bbox_and_mask` helper in `helper.py`

This is the per-page Gemini call used by `/floorplan_to_2d` under `DEFER_BBOX_TO_2D_ENDPOINT=true`.

Place near `classify_plan` in `helper.py`. Imports required: `BBOX_AND_MASK_EXTRACTOR` and `BboxAndMaskResponse` from `prompts.py` (add to the existing `from prompts import ...` block).

```python
def _extract_bbox_and_mask(credentials, client_ip_address, plan_path, page_number):
    """
    Call Gemini with the BBOX_AND_MASK_EXTRACTOR prompt for a SINGLE page.
    Returns: dict(mask_factor=..., bounding_box_offsets=[...]).

    Used by /floorplan_to_2d under DEFER_BBOX_TO_2D_ENDPOINT=true. Designed
    to be invoked from a ThreadPoolExecutor per page (max_workers=10 in caller).

    Falls back to safe defaults (matching the existing classify_plan fallback)
    if Gemini fails — the 2D pipeline must not crash on a single-page failure.
    """
    try:
        vertex_ai_client, vertex_ai_generation_config, is_cached = load_vertex_ai_client(
            credentials,
            client_ip_address,
            prompts=[BBOX_AND_MASK_EXTRACTOR],
        )
        plan_BGR = cv2.imread(str(plan_path))
        _, canvas_buffer_array = cv2.imencode(".png", plan_BGR)
        bytes_canvas = canvas_buffer_array.tobytes()
        query = Content(role="user", parts=[
            Part.from_text(f"PAGE: {page_number}"),
            Part.from_data(data=bytes_canvas, mime_type="image/png"),
        ])
        if is_cached:
            _, response = phoenix_call(
                lambda feedback_prompt, temperature: vertex_ai_client.generate_content(
                    contents=[feedback_prompt, query] if feedback_prompt else [query],
                    generation_config={**vertex_ai_generation_config, "temperature": temperature},
                ),
                max_retry=credentials["VertexAI"]["llm"]["max_retry"],
                pydantic_model=BboxAndMaskResponse,
                verify_field_counts=dict(pages=1),
            )
        else:
            _, response = phoenix_call(
                lambda feedback_prompt, temperature:
                vertex_ai_client(BBOX_AND_MASK_EXTRACTOR).generate_content(
                    contents=[feedback_prompt, query] if feedback_prompt else [query],
                    generation_config={**vertex_ai_generation_config, "temperature": temperature},
                ),
                max_retry=credentials["VertexAI"]["llm"]["max_retry"],
                pydantic_model=BboxAndMaskResponse,
                verify_field_counts=dict(pages=1),
            )
        page = response["pages"][0]
        return dict(
            mask_factor=page["mask_factor"],
            bounding_box_offsets=page["bounding_box_offsets"],
        )
    except Exception as e:
        logging.warning(f"BBOX_MASK: extraction failed for page={page_number}: {e}")
        return dict(
            mask_factor=dict(horizontal=0.0, vertical=0.0),
            bounding_box_offsets=[dict(
                offset_top_left=[0.0, 0.0],
                offset_bottom_right=[1.0, 1.0],
                title='',
                plan_type="FLOOR_PLAN",
            )],
        )
```

**Note on the file path:** the in-house path uses `plan_paths` (already preprocessed PNG files on disk). When called from `/floorplan_to_2d`, the PDF is on disk at `/tmp/floor_plan.PDF` but per-page PNGs are NOT yet rendered there (the preview path runs `preprocess` to make them, but the 2D path does not necessarily have them). See Change 6 for how the 2D endpoint renders the page before calling this helper.

### Validation

```bash
python -c "from helper import _extract_bbox_and_mask; print('OK')"
```

---

## Change 6 — Modify `/floorplan_to_2d` endpoint (main.py:978–1117)

The change is **localized** inside the `try:` block, just before `executor.submit(floorplan_to_structured_2d, ...)` (current line ~1041). All other code in the endpoint stays.

### 6.1 Add imports if not present at top of `main.py`

```python
import os
from concurrent.futures import ThreadPoolExecutor as _BboxThreadPool  # already imported as ThreadPoolExecutor
from helper import _extract_bbox_and_mask, preprocess  # `preprocess` is the existing helper used by floorplan_to_pages
```

`preprocess` is already used inside `floorplan_to_pages` (`helper.py:476–492`). Confirm it's importable from `helper` — it should be. If not, refactor minimally so it is.

### 6.2 Inside `/floorplan_to_2d`, after `elevation_map = map_floorplan_to_multipage_elevation(...)` and before `walls_2d_all = dict(pages=list())` (current line ~1018), add:

```python
defer_bbox = os.getenv("DEFER_BBOX_TO_2D_ENDPOINT", "false").lower() == "true"
if defer_bbox:
    # For pages missing mask_factor or bounding_box_offsets, extract via Gemini.
    # Parallel per-page (max_workers=10). Pages that already have them are passed through.
    pages_needing_bbox = [
        pm for pm in pages_metadata
        if not pm.get("mask_factor") or not pm.get("bounding_box_offsets")
    ]
    if pages_needing_bbox:
        logging.info(
            f"BBOX_MASK: extracting for {len(pages_needing_bbox)} of "
            f"{len(pages_metadata)} pages (others already populated)"
        )
        bbox_t0 = time.time()

        # Render each needed page to PNG. preprocess() returns the on-disk PNG path.
        with ThreadPoolExecutor(max_workers=10) as bbox_executor:
            futures_by_page = {}
            for pm in pages_needing_bbox:
                pn = pm["page_number"]
                plan_path = preprocess(pdf_path, pn)
                future = bbox_executor.submit(
                    _extract_bbox_and_mask,
                    CREDENTIALS, ip_address, plan_path, pn,
                )
                futures_by_page[pn] = future

            # Collect results and merge into pages_metadata in-place.
            for pm in pages_needing_bbox:
                pn = pm["page_number"]
                result = futures_by_page[pn].result()
                pm["mask_factor"] = result["mask_factor"]
                pm["bounding_box_offsets"] = result["bounding_box_offsets"]

        logging.info(
            f"BBOX_MASK: extracted {len(pages_needing_bbox)} pages "
            f"in {time.time() - bbox_t0:.2f}s"
        )
```

### 6.3 No other changes inside `/floorplan_to_2d`

The existing reads of `page_metadata["mask_factor"]` and `page_metadata["bounding_box_offsets"]` at lines 1049–1050 continue to work — they now read values that were either provided by UI (flag-off behavior, or future UI compatibility) or just filled in by the block above (flag-on behavior).

### 6.4 Validation

```bash
python -c "import main; print('OK')"
```

**End-to-end flag-off:** with `DEFER_BBOX_TO_2D_ENDPOINT=false`, behavior of `/floorplan_to_2d` is **identical** to today — the new block is skipped entirely.

**End-to-end flag-on:** with `DEFER_BBOX_TO_2D_ENDPOINT=true` and UI sending `page_metadata` without `mask_factor`/`bounding_box_offsets`, the new block fires. Validate:

```bash
gcloud logging read 'resource.type=cloud_run_revision AND
  resource.labels.service_name=drywall-takeoff-3d AND
  textPayload=~"BBOX_MASK:"' --limit=20
```

Should see "extracting for N of M pages" then "extracted N pages in Xs".

---

## Logging summary (search strings for monitoring)

| Search prefix              | Where emitted                                  | Meaning                                                 |
|----------------------------|------------------------------------------------|---------------------------------------------------------|
| `CLASSIFIER: batch_size=`  | `_classify_plan_inhouse`                       | Successful in-house batch with timing + demotion count   |
| `CLASSIFIER: page=`        | `_classify_plan_inhouse` per-page              | A page was demoted from FLOOR_PLAN by 0.85 threshold     |
| `CLASSIFIER: service failed, falling back to Gemini` | `classify_plan` outer | In-house service errored; falling back                  |
| `CLASSIFIER: fallback batch_size=` | `classify_plan` outer                  | The Gemini fallback completed; record latency           |
| `CLASSIFIER: total pages=` | end of `floorplan_to_preview_pages`            | Per-request rollup of preview-generation time           |
| `BBOX_MASK: extracting for`| `/floorplan_to_2d`                             | Phase-1b active; how many pages needed bbox/mask        |
| `BBOX_MASK: extracted`     | `/floorplan_to_2d`                             | Phase-1b done; rollup latency                            |
| `BBOX_MASK: extraction failed for page=` | `_extract_bbox_and_mask`         | Per-page Gemini failure; safe defaults used             |

To monitor "did fallback fire today":

```bash
gcloud logging read 'resource.type=cloud_run_revision AND
  resource.labels.service_name=drywall-takeoff-3d AND
  textPayload=~"CLASSIFIER:.*fallback"' --freshness=1d
```

---

## Validation sequence (run in order after each change)

1. After Change 1: `python -c "from helper import load_page_classifier_ID_token; print('OK')"`
2. After Change 2: `python -c "from helper import classify_plan, _classify_plan_inhouse, _classify_plan_gemini; print('OK')"`
3. After Change 3: `python -c "import main; print('OK')"`
4. After Change 4: `python -c "from prompts import BBOX_AND_MASK_EXTRACTOR, BboxAndMaskResponse; print('OK')"` plus the roundtrip in 4.3.
5. After Change 5: `python -c "from helper import _extract_bbox_and_mask; print('OK')"`
6. After Change 6: `python -c "import main; print('OK')"`
7. After all: deploy to `prj-fbm-drywall-dev` and run the manual test cases in `INTEGRATION_TESTS.md` (separate doc).

---

## Rollback

Both flags can be flipped independently via Cloud Run env vars. No code revert required to disable either change.

### Disable in-house classifier (full revert to Gemini classification)

```bash
gcloud run services update drywall-takeoff-3d \
  --region=us-central1 \
  --project=prj-fbm-drywall-dev \
  --update-env-vars=USE_INHOUSE_CLASSIFIER=false
```

### Disable deferred bbox/mask (revert to UI-supplied bbox/mask in /floorplan_to_2d)

```bash
gcloud run services update drywall-takeoff-3d \
  --region=us-central1 \
  --project=prj-fbm-drywall-dev \
  --update-env-vars=DEFER_BBOX_TO_2D_ENDPOINT=false
```

### Full code revert (if both flags off is still broken)

```bash
git checkout main
git pull
git push origin main --force-with-lease   # only if feature branch was merged
# Or redeploy previous Cloud Run revision:
gcloud run services update-traffic drywall-takeoff-3d \
  --region=us-central1 \
  --project=prj-fbm-drywall-dev \
  --to-revisions=<previous-revision-name>=100
```

(Find previous revision name with: `gcloud run revisions list --service=drywall-takeoff-3d --region=us-central1 --project=prj-fbm-drywall-dev`)

---

## Open items NOT resolved by this spec

1. ~~BigQuery mask_factor/bounding_box_offsets/plan_type nullability~~ 
   ✓ VERIFIED NULLABLE in BigQuery console (2026-05-12). Safe to write empty dicts.
2. **`drywall-page-classifier` URL** — placeholder used; replace before applying (item V2 above).
3. **`map_floorplan_to_multipage_elevation` Phase 2** — separate Gemini classification path inside `/floorplan_to_2d` (line 1017). Out of scope here.
4. **SVG generation latency inside `floorplan_to_preview_pages`** — measured by the new `CLASSIFIER: total pages=...` log line; optimize in a future phase if the per-page average is unacceptable.

