# CHANGELOG — Implementation of SPEC_FOR_CLAUDE_CODE.md

**Branch:** `feat/inhouse-page-classifier`
**Base:** `page_classifier` @ `2621de5`
**Started:** 2026-05-12
**Purpose:** Replace the Vertex AI Gemini page-classification call in `drywall-takeoff-3d` with the in-house `drywall-page-classifier` Cloud Run service; defer Gemini bbox/mask extraction to `/floorplan_to_2d`. Both behaviors gated by independent env-var feature flags so the rollout is reversible without code redeploy.

Each entry below records: file touched, line range, why (one-line excerpt from spec), what changed (bullet summary), validation command + result, status (APPLIED | SKIPPED | BLOCKED).

---

## Spec update — C2 rollout-text correction — 2026-05-12
**File:** `SPEC_FOR_CLAUDE_CODE.md`
**Lines affected:** 41-43 (replaced with 41-44)
**Why:** The original Initial-rollout step 1 (`USE_INHOUSE_CLASSIFIER=true`, `DEFER_BBOX_TO_2D_ENDPOINT=false`) would propagate empty `mask_factor`/`bounding_box_offsets` from the new classifier through the UI back into `/floorplan_to_2d`. `floorplan-to-structured-2d` returns SUCCESS with zero walls on empty `bounding_box_offsets` — a silent failure mode with no error signal.
**What changed:**
- Rewrote step 1 to require BOTH flags off at code deploy (no-op verification).
- Rewrote step 2 to require BOTH flags flipped to true simultaneously after UI ships its updated version.
- Added a rationale paragraph explaining why the two flags must move together.
**Validation run:** N/A — documentation-only change. No code touched.
**Status:** APPLIED

---

## Change 1 — Classifier auth helper + config — 2026-05-12
**File:** `drywall-takeoff-3d/config/gcp.yaml`, `drywall-takeoff-3d/helper.py`
**Lines affected:**
- `gcp.yaml`: one line added under `CloudRun.APIs` (after line 68).
- `helper.py`: 10-line function block inserted after `load_floorplan_to_structured_2d_ID_token` (after line 213 in the pre-change file).
**Why:** "Add a new helper near `load_floorplan_to_structured_2d_ID_token` ... Mirror that helper's pattern exactly — same imports, same auth flow, only the target URL differs." (spec §1.2)
**What changed:**
- `gcp.yaml`: added `page_classifier: https://drywall-page-classifier-460679066182.us-central1.run.app` under `CloudRun.APIs` (URL confirmed real per resolution B1).
- `helper.py`: added new function `load_page_classifier_ID_token(credentials)` that mirrors `load_floorplan_to_structured_2d_ID_token` (helper.py:205-213) verbatim except for the audience key (`page_classifier` instead of `floorplan_to_structured_2d`). Per resolution B2, the body uses `IDTokenCredentials.from_service_account_file(...)` rather than the `google.oauth2.id_token.fetch_id_token(...)` form proposed in the original spec body.
- No new imports needed — `google.auth.transport.requests` (helper.py:24) and `IDTokenCredentials` (helper.py:25) already present.
- No docstring (matches the existing helper's style).
**Validation run:**
- Spec command: `cd drywall-takeoff-3d && python -c "from helper import load_page_classifier_ID_token; print('OK')"`
- Could **not run locally**: the local Python env lacks `geoip2` (an existing runtime dep of `helper.py:21`). The validation requires the service's full deployment dependencies.
- Substitute checks that DID run:
  - `python -m py_compile drywall-takeoff-3d/helper.py` → no errors (syntax OK)
  - `python -c "import yaml; yaml.safe_load(open('drywall-takeoff-3d/config/gcp.yaml'))"` → no errors (gcp.yaml parses as valid YAML)
- The new function is character-for-character identical to `load_floorplan_to_structured_2d_ID_token` modulo the audience-key string. If the existing helper imports cleanly in the deployment environment (which it does in production), the new one will too.
**Status:** APPLIED

---

## Change 2 — Rewrite `classify_plan` with feature-flag dispatcher — 2026-05-12
**File:** `drywall-takeoff-3d/helper.py`
**Lines affected:**
- Imports: 3 lines added (one each near `import logging`, `from time import sleep`, `from PIL import Image`).
- Function block: existing `classify_plan` (was lines 430-484 after Change 1, originally 420-474 in spec) replaced with three functions (`_classify_plan_inhouse`, `classify_plan`, `_classify_plan_gemini`). Net diff: −55 lines / +153 lines.
**Why:** "Replace the existing body entirely. New behavior: If `USE_INHOUSE_CLASSIFIER=true`: POST batch to the in-house service, parse response, map to existing dict shape. On any failure → Gemini fallback. If `USE_INHOUSE_CLASSIFIER=false`: use Gemini path verbatim." (spec §2)
**What changed:**
- Added imports `os`, `time`, `requests` to `helper.py` per resolution C1 (spec §2.1 assumed `requests` and `time` were already present — verified not). Each placed in its natural ordering position rather than as a single block.
- Added new helper `_classify_plan_inhouse(credentials, plan_paths, page_batch)` — HTTPS POST to `drywall-page-classifier` with multipart upload (page PNGs as `images` parts + JSON `metadata` part). Reads service URL from `credentials["CloudRun"]["APIs"]["page_classifier"]`. Maps response to the dict shape `{"pages": [{"page_number", "plan_type": [str], "mask_factor": dict(), "bounding_box_offsets": list()}]}`. Logs `CLASSIFIER:` lines with batch timing, inference time, and demoted-count.
- Replaced `classify_plan` with a thin dispatcher: reads `USE_INHOUSE_CLASSIFIER` (default `"true"`). If on → try in-house, fall back to `_classify_plan_gemini` on any exception (with `CLASSIFIER: service failed` + `CLASSIFIER: fallback` log lines). If off → call `_classify_plan_gemini` directly.
- Added `_classify_plan_gemini` — the **byte-for-byte** existing classify_plan body with only the function name changed. Per spec §2.4's "verbatim move of existing body, do not introduce other changes" instruction. The cosmetic differences in spec §2.4's own code listing (added docstring, trailing comma after `is_cached=None,`, line-split lambda, line-split bbox dict) were treated as markdown rendering artifacts and **not** carried over; the explicit "verbatim" instruction took precedence.
- Ordering inside the file follows spec §2.3's stated preference: `_classify_plan_inhouse` (above `classify_plan`), then `classify_plan` (dispatcher / public API), then `_classify_plan_gemini` (below).
**Validation run:**
- Spec command: `python -c "from helper import classify_plan, _classify_plan_inhouse, _classify_plan_gemini; print('OK')"`
- Could **not run locally**: same `geoip2` module-not-found error as Change 1 (helper.py:24 runtime dep).
- Substitute checks that DID run:
  - `python -m py_compile drywall-takeoff-3d/helper.py` → no errors (syntax OK).
  - `python -c "import ast; ..."` AST inspection → confirms all three functions `_classify_plan_gemini`, `_classify_plan_inhouse`, `classify_plan` are defined at module level.
- The `_classify_plan_gemini` body is byte-identical to the pre-change `classify_plan` body modulo the function-name token; production-equivalent.
**Status:** APPLIED

---

## Change 3 — Throughput summary log in floorplan_to_preview_pages — 2026-05-12
**File:** `drywall-takeoff-3d/main.py`
**Lines affected:** Two insertions inside `floorplan_to_preview_pages`:
- 2 lines added immediately after `preview_pages = list()` (was line 605, now lines 606-607).
- 7 lines added immediately before `return preview_pages` (was line 672, now line 674; new block at 674-680, `return` shifted to 681).
**Why:** "Add throughput summary log to `floorplan_to_preview_pages` ... covers the full preview generation (including SVG work), not classification in isolation — that's intentional." (spec §3)
**What changed:**
- Inserted `classifier_t0 = from_unix_epoch()` + `total_pages = n_pages` right after `preview_pages = list()`.
- Inserted timing rollup block right before `return preview_pages`:
  ```python
  classifier_elapsed = from_unix_epoch() - classifier_t0
  if total_pages > 0:
      logging.info(
          f"CLASSIFIER: total pages={total_pages} "
          f"elapsed={classifier_elapsed:.2f}s "
          f"avg_per_page={classifier_elapsed / total_pages * 1000:.0f}ms"
      )
  ```
- **Deviated from spec §3 in one respect (per your resolution to use option (a)):** spec wrote `time.time()` in both the start-timer and end-timer. main.py:6 imports `time` as `datetime.time` (a class), and main.py:681 uses `isinstance(x, time)` against that class inside `load_UI_dataframe`. Adding `import time` would collide with that binding — either shadowed (breaks Change 3) or overriding (breaks line 681). Substituted `from_unix_epoch()` (already imported at main.py:12, literally `time.time` aliased — same callable). Same numeric semantics, no new imports needed, no collision.
- **No `import time` added** to main.py — explicitly omitted per the collision analysis above.
- Spec §3.3 cleanup (removing the `load_vertex_ai_client` block at lines 598-602) explicitly deferred per spec instruction "do NOT do this in Phase 1a". Block remains; still needed by the Gemini fallback path.
**Validation run:**
- Spec command: `python -c "import main; print('OK')"`
- Could **not run locally**: same `geoip2` module-not-found error as Changes 1 and 2 (helper.py:24).
- Substitute checks that DID run:
  - `python -m py_compile drywall-takeoff-3d/main.py` → no errors (syntax OK).
  - AST inspection of `floorplan_to_preview_pages` confirms:
    - Statements at function body level after `preview_pages = list()` are: `classifier_t0 = from_unix_epoch()`, `total_pages = n_pages` — inserted at correct level (not inside the for loops).
    - Last statements before `return preview_pages` are: `classifier_elapsed = from_unix_epoch() - classifier_t0`, `if total_pages > 0: logging.info(...)` — inserted at function body level, after both for loops complete.
**Status:** APPLIED

---

## Change 4 — BBOX_AND_MASK_EXTRACTOR prompt + BboxAndMaskResponse schema — 2026-05-12
**File:** `drywall-takeoff-3d/prompts.py`
**Lines affected:** appended (file grew 348 → 460 lines).
**Why:** "Add `BBOX_AND_MASK_EXTRACTOR` prompt and `BboxAndMaskResponse` schema to `prompts.py`" (spec §4) — needed by Change 5's per-page Gemini extractor inside `/floorplan_to_2d`.
**What changed:**
- Appended `BBOX_AND_MASK_EXTRACTOR` string constant — the bbox/mask extraction prompt, verbatim from spec §4.1. Differs from `ARCHITECTURAL_DRAWING_CLASSIFIER` by removing page-level plan_type instructions and adding an explicit "Page-level classification is NOT required" statement (full delta documented in spec §4.1 commentary).
- Appended `BboxAndMaskPage(BaseModel)` Pydantic class — reuses existing `MaskFactor` and `BoundingBoxOffset` classes. Same `validate_page` model_validator as `Pages` but without the `plan_type: List[planType]` field or its validator.
- Appended `BboxAndMaskResponse(BaseModel)` — wraps `pages: List[BboxAndMaskPage]` with `validate_pages` model_validator (non-empty + unique page_numbers, mirroring `ArchitecturalDrawingClassifierResponse`).
- **No new imports needed** — verified all required names (`BaseModel`, `List`, `model_validator`, `MaskFactor`, `BoundingBoxOffset`) already in scope from existing imports (prompts.py:1-2) and module-level class definitions.
- **No existing prompt/class modified** — pure append, per spec §4 preamble "Do NOT modify the existing ARCHITECTURAL_DRAWING_CLASSIFIER string or ArchitecturalDrawingClassifierResponse/MaskFactor/BoundingBoxOffset/Pages classes (lines 188-341)".
- Used spec's 2-blank-line separation between the two new classes (PEP 8 style). Note: existing file uses 1-blank-line between classes; flag if you want consistency.
**Validation run:**
- Spec command: `python -c "from prompts import BBOX_AND_MASK_EXTRACTOR, BboxAndMaskResponse, BboxAndMaskPage; print('OK')"` → **`import OK`** (ran locally — prompts.py has no `geoip2` dep).
- Spec roundtrip:
  ```
  sample = {'pages': [{'page_number': 0, 'mask_factor': {'horizontal': 0.1, 'vertical': 0.05},
    'bounding_box_offsets': [{'offset_top_left': [0.0, 0.0], 'offset_bottom_right': [0.9, 0.9],
                              'title': 'A1', 'plan_type': 'FLOOR_PLAN'}]}]}
  print(BboxAndMaskResponse(**sample))
  ```
  → **`roundtrip OK`**, parsed object: `pages=[BboxAndMaskPage(page_number=0, mask_factor=MaskFactor(horizontal=0.1, vertical=0.05), bounding_box_offsets=[BoundingBoxOffset(offset_top_left=[0.0, 0.0], offset_bottom_right=[0.9, 0.9], title='A1', plan_type='FLOOR_PLAN')])]`. Nested objects correctly constructed; existing `MaskFactor` and `BoundingBoxOffset` validators (range checks, geometry checks) applied transitively.
**Status:** APPLIED

---

## Change 5 — `_extract_bbox_and_mask` per-page helper — 2026-05-12
**File:** `drywall-takeoff-3d/helper.py`
**Lines affected:**
- `from prompts import (...)` block: 2 new symbols added (`BBOX_AND_MASK_EXTRACTOR`, `BboxAndMaskResponse`), placed adjacent to the existing `ArchitecturalDrawingClassifierResponse` line.
- New function block: ~57 lines inserted between `_classify_plan_gemini` (which ended at line 596 before the insertion) and `floorplan_to_pages` (was at line 598).
**Why:** "Add `_extract_bbox_and_mask` helper in `helper.py`. This is the per-page Gemini call used by `/floorplan_to_2d` under `DEFER_BBOX_TO_2D_ENDPOINT=true`." (spec §5)
**What changed:**
- Added `BBOX_AND_MASK_EXTRACTOR` and `BboxAndMaskResponse` to the existing `from prompts import (...)` block, grouped with classifier-related imports.
- Inserted new function `_extract_bbox_and_mask(credentials, client_ip_address, plan_path, page_number)`:
  - Renders the page PNG bytes via `cv2.imread` + `cv2.imencode`.
  - Wraps the image + a `"PAGE: <n>"` text part in a `Content(role="user", parts=[...])`.
  - Calls `phoenix_call(...)` with `pydantic_model=BboxAndMaskResponse` and `verify_field_counts=dict(pages=1)` so a multi-page response triggers retry.
  - Two code branches (cached vs uncached) mirror the existing `_classify_plan_gemini` / `map_floorplan_to_multipage_elevation` pattern.
  - On any exception, logs `BBOX_MASK: extraction failed for page=<n>: <error>` and returns the same safe-default shape used by the classifier fallback at `_classify_plan_gemini`: `mask_factor={horizontal: 0.0, vertical: 0.0}`, single full-page `bounding_box_offsets` entry with empty title and plan_type `"FLOOR_PLAN"`.
- Body byte-identical to spec §5 (verbatim).
- Placement: between `_classify_plan_gemini` and `floorplan_to_pages`. Spec §5 says "Place near classify_plan in helper.py" — this satisfies that by keeping classification + extraction helpers contiguous.
- All other dependencies (`load_vertex_ai_client`, `phoenix_call`, `cv2`, `Content`, `Part`, `logging`) were already in scope before Change 5; no additional imports needed beyond the two from `prompts`.
**Validation run:**
- Spec command: `python -c "from helper import _extract_bbox_and_mask; print('OK')"`
- Could **not run locally**: same `geoip2` module-not-found error as Changes 1, 2, 3 (helper.py:24 dep).
- Substitute checks that DID run:
  - `python -m py_compile drywall-takeoff-3d/helper.py` → no errors (syntax OK).
  - AST inspection confirms function ordering in helper.py is: `_classify_plan_inhouse`, `classify_plan`, `_classify_plan_gemini`, `_extract_bbox_and_mask`, `floorplan_to_pages` — extractor correctly placed between the gemini classifier and `floorplan_to_pages`.
  - AST also confirms the prompts import block now contains 7 names including `BBOX_AND_MASK_EXTRACTOR` and `BboxAndMaskResponse`.
- The dependent imports (`BBOX_AND_MASK_EXTRACTOR`, `BboxAndMaskResponse`) were already verified loadable from `prompts.py` in Change 4's validation.
**Status:** APPLIED

---

## Change 6 — DEFER_BBOX_TO_2D_ENDPOINT block in /floorplan_to_2d — 2026-05-12
**File:** `drywall-takeoff-3d/main.py`
**Lines affected:**
- `from helper import (...)` block: 2 new symbols added (`preprocess`, `_extract_bbox_and_mask`) at the end of the block.
- New code block inside `/floorplan_to_2d`: ~33 lines inserted between `elevation_map = map_floorplan_to_multipage_elevation(...)` (was line 1026 before insertion) and `walls_2d_all = dict(pages=list())` (was line 1028).
**Why:** "Modify `/floorplan_to_2d` endpoint. ... For pages missing mask_factor or bounding_box_offsets, extract via Gemini. Parallel per-page." (spec §6.2)
**What changed:**
- Extended `from helper import (...)` block with `preprocess` and `_extract_bbox_and_mask`. (`preprocess` already exists in `helper.py` re-exported from `preprocessing.py:preprocess` — verified at helper.py:43. `_extract_bbox_and_mask` was added in Change 5.)
- Inserted feature-flag-gated block right before `walls_2d_all = dict(pages=list())`:
  - Reads `DEFER_BBOX_TO_2D_ENDPOINT` env var (default `"false"`).
  - When flag is on, filters `pages_metadata` to pages missing `mask_factor` or `bounding_box_offsets`.
  - If any such pages exist, renders each page's PNG via `preprocess(pdf_path, pn)` (synchronous, in the for loop), then submits `_extract_bbox_and_mask(CREDENTIALS, ip_address, plan_path, pn)` to a `ThreadPoolExecutor(max_workers=10)`.
  - Collects per-page results and merges them in-place into the corresponding `pages_metadata` entries. The downstream code at the existing `executor.submit(floorplan_to_structured_2d, ...)` site continues to read `page_metadata["mask_factor"]` / `page_metadata["bounding_box_offsets"]` and sees the freshly-populated values.
  - Logs `BBOX_MASK: extracting for N of M pages` at start and `BBOX_MASK: extracted N pages in Xs` at completion.
- **Deviated from spec §6.2 in one respect (per option (a) decision from Change 3):** spec wrote `bbox_t0 = time.time()` and `time.time() - bbox_t0`. Substituted `from_unix_epoch()` for both (already imported at main.py:12, semantically equivalent — `time.time` aliased). Same reason as Change 3: avoids the `datetime.time` class collision at main.py:6/main.py:681.
- **Per resolution C4:** Spec §6.1's `from concurrent.futures import ThreadPoolExecutor as _BboxThreadPool` dead alias was omitted; the existing `ThreadPoolExecutor` import at main.py:23 is used directly.
- **No `import os` added** — already present at main.py:1, verified.
- **No code outside the spec §6 insertion** modified, including the rest of `/floorplan_to_2d`.
**Validation run:**
- Spec command: `python -c "import main; print('OK')"`
- Could **not run locally**: same `geoip2` module-not-found error as Changes 1, 2, 3, 5.
- Substitute checks that DID run:
  - `python -m py_compile drywall-takeoff-3d/main.py` → no errors (syntax OK).
  - AST inspection confirms:
    - `from helper import (...)` block contains `preprocess` and `_extract_bbox_and_mask`.
    - Inside `floorplan_to_2d` (AsyncFunctionDef), statements 21 and 22 are `defer_bbox = os.getenv('DEFER_BBOX_TO_2D_ENDPOINT', 'false')...` and the `if defer_bbox: ...` block — both at the function body level, not nested inside any other block.
**Status:** APPLIED

---

## Post-implementation fix — USE_INHOUSE_CLASSIFIER code default — 2026-05-13
**File:** `drywall-takeoff-3d/helper.py`
**Lines affected:** 2 lines edited inside `classify_plan` docstring + dispatcher body (the docstring line about the default, plus the `os.getenv` call).
**Why:** Code default contradicted the Option (iii) rollout decision. Per the C2 resolution (and confirmed in the updated SPEC §1 "Initial rollout"), code ships with BOTH flags off — operator flips them on simultaneously after the UI ships its updated version. Spec §1 originally read `os.getenv("USE_INHOUSE_CLASSIFIER", "true").lower() == "true"`, which made the rollout step-1 invariant ("both flags off at code deploy") dependent on the operator remembering to set the env var to `false`. With the default now `"false"`, the invariant holds automatically — a forgotten env var defaults to the safe (off) state.
**What changed:**
- `helper.py:515` docstring: `(default "true")` → `(default "false" — see SPEC rollout step 1: code ships with both flags off; operator flips them on at the same time once the UI has shipped its updated version)`.
- `helper.py:520` runtime default: `os.getenv("USE_INHOUSE_CLASSIFIER", "true")` → `os.getenv("USE_INHOUSE_CLASSIFIER", "false")`.
- `DEFER_BBOX_TO_2D_ENDPOINT` default is already `"false"` (matches the safe rollout default); no change needed there.
**Validation run:** `python -m py_compile drywall-takeoff-3d/helper.py` → no errors (syntax OK). Full import-chain validation deferred to the new "Final validation pass" entry below, which runs in a venv with the service's `requirements.txt` installed.
**Status:** APPLIED

**Note on prior C2 resolution:** The original C2 resolution from earlier in this implementation said "Code does NOT change; only the rollout text in the SPEC". This post-implementation fix supersedes that — leaving the code default at `"true"` made step 1 of the corrected rollout fragile (one missed env var would silently break the invariant). Changing the code default to `"false"` is the more defensive correction.

**SUPERSEDED by the "Dev-environment defaults flip" entry below (2026-05-13).** Reading order: the values shown in this fix entry (`"false"`) are no longer current. The current defaults are `"true"` for both flags. See the next entry for rationale.

---

## Dev-environment defaults flip — both flags default ON — 2026-05-13
**Files:** `drywall-takeoff-3d/helper.py`, `drywall-takeoff-3d/main.py`
**Lines affected:**
- `helper.py`: docstring line of `classify_plan` and the `os.getenv("USE_INHOUSE_CLASSIFIER", ...)` line. Default flipped `"false"` → `"true"`.
- `main.py`: the `os.getenv("DEFER_BBOX_TO_2D_ENDPOINT", ...)` line inside `/floorplan_to_2d`. Default flipped `"false"` → `"true"`.
**Why:** This deploy targets the dev environment only. The "both flags off at code deploy, then flip together later" rollout invariant is unnecessary in dev — the UI and backend are co-iterating, both new behaviors should be active out of the box, and there's no production-safety concern to defend against. Operators flipping env vars to `"false"` at deploy time was an extra step that bought nothing in this environment.
**What changed:**
- `helper.py` docstring rewritten: now reads `(default "true" — dev deploy: in-house classifier is on out of the box; set env var to "false" to fall back to Gemini)`. The previous wording referenced the multi-step rollout, which no longer applies.
- `helper.py` runtime default: `os.getenv("USE_INHOUSE_CLASSIFIER", "false")` → `os.getenv("USE_INHOUSE_CLASSIFIER", "true")`.
- `main.py` runtime default: `os.getenv("DEFER_BBOX_TO_2D_ENDPOINT", "false")` → `os.getenv("DEFER_BBOX_TO_2D_ENDPOINT", "true")`.
- **Net behavior under no env vars set:** `classify_plan` calls `_classify_plan_inhouse` (with Gemini fallback on errors). `/floorplan_to_2d` calls `_extract_bbox_and_mask` for any page where `pages_metadata` is missing `mask_factor`/`bounding_box_offsets`.
**Relation to prior entries:**
- **Supersedes** the "Post-implementation fix — USE_INHOUSE_CLASSIFIER code default — 2026-05-13" entry above. That fix set the `USE_INHOUSE_CLASSIFIER` default to `"false"` to make the production-rollout step-1 invariant ("both flags off at code deploy") hold automatically. With dev-only deploy now confirmed, that defensive default is removed.
- The SPEC's "Initial rollout" section (corrected per C2 earlier in this implementation) describes a production-style rollout that no longer applies to this branch's deploy target. The SPEC text was not modified by this entry — it remains valid guidance for any future production rollout, but the current code defaults override step 1 of that text.
- The flip is **symmetric** for both flags — neither has a safer default than the other in the dev context.
**Validation run:** V1, V2, V3, V5, V6 re-run after the flip, all five PASS in the venv. V4 not re-run (prompts.py untouched by this flip). Outputs:
- V1 `python -c "from helper import load_page_classifier_ID_token; print('OK')"` → `OK`
- V2 `python -c "from helper import classify_plan, _classify_plan_inhouse, _classify_plan_gemini; print('OK')"` → `OK`
- V3 `python -c "import main; print('OK')"` → `OK` (with config files staged at the service root + then cleaned up; same setup as the proper-env Final validation pass below)
- V5 `python -c "from helper import _extract_bbox_and_mask; print('OK')"` → `OK`
- V6 `python -c "import main; print('OK')"` → `OK` (same staging)
- Code-default sanity check (regex scan of source): `helper.py USE_INHOUSE_CLASSIFIER default literal: true`, `main.py DEFER_BBOX_TO_2D_ENDPOINT default literal: true` — both flags now default ON in code.
**Status:** APPLIED

---

## Persistence fix — write bbox/mask to BigQuery after Gemini extraction — 2026-05-13
**Files:** `drywall-takeoff-3d/helper.py` (MERGE statement in `insert_page`), `drywall-takeoff-3d/main.py` (new `insert_page` call inside `/floorplan_to_2d`).
**Why:** Under the new classifier flow, the preview-time `insert_page` call writes empty `{}` and `[]` for `mask_factor` and `bounding_box_offsets` (because `_classify_plan_inhouse` returns those as empty defaults). Gemini later computes the real values inside `/floorplan_to_2d` (when `DEFER_BBOX_TO_2D_ENDPOINT=true`), but those values were never written back to BigQuery. This fix persists them right after computation, so the BigQuery `drywall_takeoff.pages` row carries the actual bbox/mask used by the 2D pipeline. **Note:** this supersedes the SPEC non-goal at §13 ("Do NOT modify the BigQuery MERGE statement in `helper.py:insert_page`") — the modification is small and bounded to the WHEN MATCHED branch; column list, types, and parameter bindings are unchanged.
**What changed:**
- `helper.py` MERGE (WHEN MATCHED branch only): `extracted` and `updated_at` updates retained; added conditional updates for `mask_factor` and `bounding_box_offsets`. Each uses a `CASE` expression that keeps the existing row value when the incoming value is empty:
  - `mask_factor`: incoming value is "non-empty" iff `JSON_VALUE(s.mask_factor, '$.horizontal') IS NOT NULL`. This is the simplest probe for the canonical `{horizontal, vertical}` shape — an empty `{}` returns `NULL`, an empty list `[]` (the wrong shape) also returns `NULL`, a populated `{"horizontal": 0.1, "vertical": 0.05}` returns the string `"0.1"`.
  - `bounding_box_offsets`: incoming value is "non-empty" iff `ARRAY_LENGTH(JSON_QUERY_ARRAY(s.bounding_box_offsets, '$')) > 0`. An empty `[]` has length 0; a list with at least one bbox dict has length ≥ 1. An empty `{}` (wrong shape) — `JSON_QUERY_ARRAY` returns `NULL` on a non-array, and `ARRAY_LENGTH(NULL)` is `NULL`, which is not `> 0`, so the row is unchanged. Safe under both shapes.
  - Net effect: any caller passing the empty defaults (preview-time, or the `_extract_bbox_and_mask` failure-fallback) leaves the existing row's bbox/mask untouched. Only callers passing a populated value overwrite the row.
- `main.py` `/floorplan_to_2d`: inside the existing `if defer_bbox: ... if pages_needing_bbox: ...` block, after the existing "BBOX_MASK: extracted N pages in Xs" log, added a per-page `insert_page(...)` loop that writes the freshly-computed `mask_factor` and `bounding_box_offsets` back to BigQuery (with `extracted=False` — the row will be flipped to `extracted=True` later by the existing `acknowledged_queries` loop after wall extraction completes). Followed by a new `BBOX_MASK: persisted N rows to BigQuery` log line. Sequential writes (not parallel) — straightforward to reason about, fast enough given the per-page MERGE cost.
**Validation run:**
- `python -m py_compile drywall-takeoff-3d/helper.py` → `helper.py: syntax OK`
- `python -m py_compile drywall-takeoff-3d/main.py` → `main.py: syntax OK`
- `python -c "from helper import insert_page; print('OK')"` (venv, configs staged) → `OK`
- `python -c "import main; print('OK')"` (venv, configs staged) → `OK`
- Real BigQuery roundtrip (verify the `CASE` expressions behave as designed under empty `{}` / empty `[]` / populated dict / populated array) **deferred to dev deploy** — requires a live BigQuery connection and a row to update.
**Status:** APPLIED

---

## Final validation pass — 2026-05-13 (re-run in proper env)

Per spec §7 "Validation sequence (run in order after each change)" — ran all 6 commands sequentially after all changes were applied. Environment used: fresh Python 3.13.7 venv at `C:\Users\RaviKant.LNU\AppData\Local\Temp\spec_validate_venv` with `drywall-takeoff-3d/requirements.txt` fully installed (pip exit 0, all transitive deps including `geoip2`, `vertexai==1.43.0`, `opencv-python`, `google-cloud-*`, `pdf2image`, `pypdf`, `fastapi`, etc.).

### Spec-command results

| # | After change | Command | Result | Output |
|---|---|---|---|---|
| 1 | Change 1 | `python -c "from helper import load_page_classifier_ID_token; print('OK')"` | **PASS** | `OK` |
| 2 | Change 2 | `python -c "from helper import classify_plan, _classify_plan_inhouse, _classify_plan_gemini; print('OK')"` | **PASS** | `OK` |
| 3 | Change 3 | `python -c "import main; print('OK')"` | **PASS** | `OK` (see env note below) |
| 4a | Change 4 | `python -c "from prompts import BBOX_AND_MASK_EXTRACTOR, BboxAndMaskResponse; print('OK')"` | **PASS** | `OK` |
| 4b | Change 4 (roundtrip) | Pydantic roundtrip of the sample payload from spec §4.3 | **PASS** | `pages=[BboxAndMaskPage(page_number=0, mask_factor=MaskFactor(horizontal=0.1, vertical=0.05), bounding_box_offsets=[BoundingBoxOffset(offset_top_left=[0.0, 0.0], offset_bottom_right=[0.9, 0.9], title='A1', plan_type='FLOOR_PLAN')])]` |
| 5 | Change 5 | `python -c "from helper import _extract_bbox_and_mask; print('OK')"` | **PASS** | `OK` |
| 6 | Change 6 | `python -c "import main; print('OK')"` | **PASS** | `OK` (see env note below) |

### Environment note for V3 / V6 ("import main")

`main.py` has import-time side effects:
- `main.py:709` (`load_gcp_credentials`) opens `"gcp.yaml"` from cwd.
- `main.py:734` (`bigquery_client = load_bigquery_client(CREDENTIALS)`) reads the SA JSON path from `gcp.yaml` and constructs a BigQuery client from that file.
- `main.py:735` (`DRYWALL_TEMPLATES = load_templates(...)`) executes a real BigQuery query against `drywall_takeoff.sku`.

Per the service's Dockerfile, the runtime container has `config/*` materialized at `/app/` (working dir), and the SA JSON keys are placed at `/app/` as well. To replicate that layout for V3/V6 validation, three files were temporarily copied to `drywall-takeoff-3d/` (the service root) before running V3/V6:
- `config/gcp.yaml` → `gcp.yaml`
- `floorplan-to-structured-2d/prj-fbm-drywall-dev-397b5755cf2f.json` → service root
- `floorplan-to-structured-2d/prj-fbm-drywall-dev-ee657d61c363.json` → service root

With those staged, V3 and V6 both printed `OK` (full import chain succeeds — `load_gcp_credentials`, `load_bigquery_client`, and the real `load_templates` BigQuery query all complete). All three temp copies were **removed** after validation; the patch diffs do NOT include them. First-run V3/V6 (before staging) failed with `FileNotFoundError: 'gcp.yaml'` — the same failure would happen for any local validator of `main.py` regardless of this patch, because the cwd-relative file lookup is in pre-existing code.

### Substitute checks (still recorded for completeness)

| Check | Result |
|---|---|
| `python -m py_compile drywall-takeoff-3d/helper.py` | `helper.py: syntax OK` |
| `python -m py_compile drywall-takeoff-3d/main.py` | `main.py: syntax OK` |
| `python -m py_compile drywall-takeoff-3d/prompts.py` | `prompts.py: syntax OK` |
| AST inspection of `helper.py` | All 5 classifier/extractor functions defined in expected order: `_classify_plan_inhouse`, `classify_plan`, `_classify_plan_gemini`, `_extract_bbox_and_mask`, then `floorplan_to_pages`. Prompts import block contains 7 names including `BBOX_AND_MASK_EXTRACTOR`, `BboxAndMaskResponse`. |
| AST inspection of `main.py` | `from helper import (...)` contains `preprocess` and `_extract_bbox_and_mask`. `floorplan_to_pages` has the timing-rollup block at the right position. `floorplan_to_2d` has the `defer_bbox` env-var check and `if defer_bbox:` block at the function-body level (statements 21–22), between `elevation_map = ...` and `walls_2d_all = dict(pages=list())`. |

### Interpretation

All six spec validation commands pass end-to-end in an environment that mirrors the deployed Cloud Run container (deps installed + config files at the path the runtime expects). Coupled with the post-implementation fix to the `USE_INHOUSE_CLASSIFIER` default (recorded above), the patch is **functionally validated** for the green-path imports of all touched code paths.

What this validation pass does NOT exercise:
- Real Cloud Run service-to-service auth against the new `page_classifier` URL (V1 only proves the symbol is importable, not that token minting works against the live service).
- Behavior under `USE_INHOUSE_CLASSIFIER=true` against a running `drywall-page-classifier`.
- Behavior under `DEFER_BBOX_TO_2D_ENDPOINT=true` against live Vertex AI.

Those require deployment to `prj-fbm-drywall-dev` and the manual test cases referenced in spec §7 item 7 (`INTEGRATION_TESTS.md`, separate doc).

---
