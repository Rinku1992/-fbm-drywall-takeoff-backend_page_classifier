import json
from json.decoder import JSONDecodeError
import logging
import os
import hashlib
from pathlib import Path
import datetime
from time import sleep
import time
from pypdf import PdfReader, PdfWriter
from io import BytesIO
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import subprocess
from collections import defaultdict

import math
import random
random.seed(0)
import cv2
from PIL import Image
import requests

import geoip2.database as geoip2_database
from google.cloud import bigquery
from google.cloud.storage import Client as CloudStorageClient
import google.auth.transport.requests
from google.oauth2.service_account import IDTokenCredentials
from google.oauth2 import service_account
from google.cloud.pubsub_v1 import SubscriberClient
from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable, DeadlineExceeded
import vertexai
from vertexai.generative_models import GenerativeModel
from vertexai.generative_models import Content, Part
from vertexai.caching import CachedContent

from prompts import (
    FLOORPLAN_TO_MULTIPAGE_ELEVATION_MAPPER,
    FloorplanToMultipageElevationMapperResponse,
    ARCHITECTURAL_DRAWING_CLASSIFIER,
    ArchitecturalDrawingClassifierResponse,
    BBOX_AND_MASK_EXTRACTOR,
    BboxAndMaskResponse,
    FEEDBACK_GENERATOR
)
from preprocessing import preprocess


def load_bigquery_client(credentials):
    bigquery_client = bigquery.Client.from_service_account_json(credentials["GBQServer"]["service_account_key"])
    return bigquery_client

def bigquery_run(credentials, bigquery_client, GBQ_query, job_config=dict()):
    job_config = bigquery.QueryJobConfig(
        destination_encryption_configuration=bigquery.EncryptionConfiguration(
            kms_key_name=credentials["GBQServer"]["KMS_key"]
        ),
        **job_config
    )
    query_output = bigquery_client.query(GBQ_query, job_config=job_config)
    return query_output

def sha256(path, chunk_size=8192):
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def upload_floorplan(plan_path, plan_id, project_id, credentials, index=None, directory=None):
    client = CloudStorageClient()
    page_number = Path(plan_path.stem).suffix
    if page_number:
        blob_object_name = Path(str(plan_path).replace(page_number, '')).name
    else:
        blob_object_name = plan_path.name
    bucket = client.bucket(credentials["CloudStorage"]["bucket_name"])
    if directory:
        if index:
            blob_path = f"{project_id.lower()}/{plan_id.lower()}/{index}/{directory}/{blob_object_name}"
        else:
            blob_path = f"{project_id.lower()}/{plan_id.lower()}/{directory}/{blob_object_name}"
    else:
        if index:
            blob_path = f"{project_id.lower()}/{plan_id.lower()}/{index}/{blob_object_name}"
        else:
            blob_path = f"{project_id.lower()}/{plan_id.lower()}/{blob_object_name}"
    blob = bucket.blob(blob_path)

    blob.upload_from_filename(plan_path)
    return f"gs://{credentials["CloudStorage"]["bucket_name"]}/{blob_path}"

def insert_model_2d(
    model_2d,
    scale,
    page_number,
    plan_id,
    user_id,
    project_id,
    GCS_URL_floorplan_page,
    GCS_URL_target_drywalls_page,
    bigquery_client,
    credentials,
    page_section_number=None,
    page_sections=None,
    ):
    if not page_section_number:
        page_section_number = 'I'
    if not page_sections:
        GBQ_query = f"SELECT page_sections FROM `drywall_takeoff.models` WHERE LOWER(project_id) = LOWER('{project_id}') AND LOWER(plan_id) = LOWER('{plan_id}') AND page_number = {page_number} AND page_section_number = '{page_section_number}';"
        query_output = bigquery_run(credentials, bigquery_client, GBQ_query).result()
        page_sections = list(query_output)[0].page_sections
    if not model_2d.get("metadata", None):
        GBQ_query = f"SELECT model_2d.metadata FROM `drywall_takeoff.models` WHERE LOWER(project_id) = LOWER('{project_id}') AND LOWER(plan_id) = LOWER('{plan_id}') AND page_number = {page_number} AND page_section_number = '{page_section_number}';"
        query_output = bigquery_run(credentials, bigquery_client, GBQ_query).result()
        metadata = list(query_output)[0].metadata
        metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
        model_2d["metadata"] = metadata
    GBQ_query = """
    MERGE `drywall_takeoff.models` t
    USING (
        SELECT
            @plan_id AS plan_id,
            @project_id AS project_id,
            @user_id AS user_id,
            @page_number AS page_number,
            @page_sections AS page_sections,
            @page_section_number AS page_section_number,
            @model_2d AS model_2d,
            @source AS source,
            @target_drywalls AS target_drywalls,
            @scale AS scale,
    ) s
    ON LOWER(t.project_id) = LOWER(s.project_id) AND LOWER(t.plan_id) = LOWER(s.plan_id) AND t.page_number = s.page_number AND t.page_section_number = s.page_section_number
    WHEN MATCHED THEN
    UPDATE SET
        model_2d = s.model_2d,
        scale = COALESCE(NULLIF(s.scale, ''), t.scale),
        user_id = @user_id,
        updated_at = CURRENT_TIMESTAMP()
    WHEN NOT MATCHED THEN
    INSERT (
        plan_id,
        project_id,
        user_id,
        page_number,
        page_sections,
        page_section_number,
        scale,
        model_2d,
        model_3d,
        takeoff,
        source,
        target_drywalls,
        created_at,
        updated_at
    )
    VALUES (
        s.plan_id,
        s.project_id,
        s.user_id,
        s.page_number,
        s.page_sections,
        s.page_section_number,
        s.scale,
        s.model_2d,
        JSON '{}',
        JSON '{}',
        s.source,
        s.target_drywalls,
        CURRENT_TIMESTAMP(),
        CURRENT_TIMESTAMP()
    );
    """
    job_config = dict(
        query_parameters=[
            bigquery.ScalarQueryParameter("plan_id", "STRING", plan_id),
            bigquery.ScalarQueryParameter("project_id", "STRING", project_id),
            bigquery.ScalarQueryParameter("user_id", "STRING", user_id),
            bigquery.ScalarQueryParameter("page_number", "INT64", page_number),
            bigquery.ScalarQueryParameter("page_sections", "INT64", page_sections),
            bigquery.ScalarQueryParameter("page_section_number", "STRING", page_section_number),
            bigquery.ScalarQueryParameter("scale", "STRING", scale),
            bigquery.ScalarQueryParameter("model_2d", "JSON", model_2d),
            bigquery.ScalarQueryParameter("source", "STRING", GCS_URL_floorplan_page),
            bigquery.ScalarQueryParameter("target_drywalls", "STRING", GCS_URL_target_drywalls_page)
        ]
    )

    query_output = bigquery_run(credentials, bigquery_client, GBQ_query, job_config=job_config).result()
    return query_output

def is_duplicate(bigquery_client, credentials, pdf_path, project_id):
    sha_256 = sha256(pdf_path)
    GBQ_query = f"SELECT plan_id, sha256, status FROM `drywall_takeoff.plans` WHERE LOWER(project_id) = LOWER('{project_id}');"
    query_output = bigquery_run(credentials, bigquery_client, GBQ_query).result()
    for plan_target in list(query_output):
        if plan_target.sha256 == sha_256:
            if plan_target.status == "FAILED":
                delete_plan(credentials, bigquery_client, plan_target.plan_id, project_id)
                return False
            return plan_target.plan_id
    return False

def delete_plan(credentials, bigquery_client, plan_id, project_id):
    GBQ_query = f"DELETE FROM `drywall_takeoff.plans` WHERE LOWER(project_id) = LOWER('{project_id}') AND LOWER(plan_id) = LOWER('{plan_id}');"
    query_output = bigquery_run(credentials, bigquery_client, GBQ_query).result()
    return query_output

def load_floorplan_to_structured_2d_ID_token(credentials):
    auth_req = google.auth.transport.requests.Request()
    service_account_credentials = IDTokenCredentials.from_service_account_file(
        credentials["service_drywall_account_key"],
        target_audience=credentials["CloudRun"]["APIs"]["floorplan_to_structured_2d"]
    )
    service_account_credentials.refresh(auth_req)
    id_token = service_account_credentials.token
    return id_token

def load_page_classifier_ID_token(credentials):
    auth_req = google.auth.transport.requests.Request()
    service_account_credentials = IDTokenCredentials.from_service_account_file(
        credentials["service_drywall_account_key"],
        target_audience=credentials["CloudRun"]["APIs"]["page_classifier"]
    )
    service_account_credentials.refresh(auth_req)
    id_token = service_account_credentials.token
    return id_token

def load_templates(bigquery_client, credentials):
    GBQ_query = f"SELECT * FROM `{credentials["GBQServer"]["table_name_sku"]}`"
    product_templates = list(bigquery_run(credentials, bigquery_client, GBQ_query).result())

    logging.info("SYSTEM: Product Templates retrieved successfully")
    product_templates_target = list()
    cached_templates_sku = list()
    for product_template in product_templates:
        product_template = dict(product_template)
        if product_template["sku_id"] in cached_templates_sku:
            continue
        cached_templates_sku.append(product_template["sku_id"])
        product_template["sku_variant"] = f"{product_template["sku_id"]} - {product_template["sku_description"]}"
        product_template["color_code"] = [product_template["color_code"]['b'], product_template["color_code"]['g'], product_template["color_code"]['r']]
        product_templates_target.append(product_template)
    return product_templates_target

def query_drywall(query_sku_variant, drywall_templates):
    for drywall_template in drywall_templates:
        if drywall_template["sku_variant"] == query_sku_variant:
            return drywall_template

def load_subscriber_client(credentials):
    credentials_SA = service_account.Credentials.from_service_account_file(credentials["PubSub"]["service_account_key"])
    subscriber = SubscriberClient(credentials=credentials_SA)
    return subscriber

def query_subscriber_messages(credentials, subscriber_client, queries):
    credentials_SA = service_account.Credentials.from_service_account_file(credentials["PubSub"]["service_account_key"])
    subscription_path = subscriber_client.subscription_path(credentials_SA.project_id, credentials["PubSub"]["subscription_name"])
    try:
        response = subscriber_client.pull(
            request=dict(subscription=subscription_path, max_messages=credentials["PubSub"]["max_messages"]),
            timeout=credentials["PubSub"]["timeout"]
        )
    except DeadlineExceeded:
        return False, list()

    acknowledged_queries = list()
    for received_message in response.received_messages:
        try:
            message = json.loads(received_message.message.data.decode("utf-8"))
            for query in queries:
                if query == message:
                    subscriber_client.acknowledge(
                        request=dict(subscription=subscription_path, ack_ids=[received_message.ack_id])
                    )
                    acknowledged_queries.append(query)
                    if len(acknowledged_queries) == len(queries):
                        return True, acknowledged_queries
        except JSONDecodeError:
            continue
    return False, acknowledged_queries

def load_vertex_ai_client(credentials, ip_address, prompts=None, default_region="us-central1"):
    with open(credentials["VertexAI"]["service_account_key"], 'r') as f:
        project_id = json.load(f)["project_id"]
    region = load_nearest_region(
        ip_address,
        credentials["geolite_database"],
        credentials["VertexAI"]["llm"]["available_regions"],
        default_region=default_region
    )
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

def load_nearest_region(ip_address, geolite_database, available_regions, default_region="us-central1"):
    def _compute_haversine_distance(latitude_1, longitude_1, latitude_2, longitude_2):
        R = 6371
        d_latitude = math.radians(latitude_2-latitude_1)
        d_longitude = math.radians(longitude_2-longitude_1)
        a = math.sin(d_latitude/2)**2 + math.cos(math.radians(latitude_1)) * math.cos(math.radians(latitude_2)) * math.sin(d_longitude/2)**2
        return 2*R*math.asin(math.sqrt(a))

    if not ip_address or "," not in ip_address:
        return default_region
    if ip_address and "," in ip_address:
        ip_address = ip_address.split(",")[0].strip()
    geoip2_reader = geoip2_database.Reader(geolite_database)
    try:
        response = geoip2_reader.city(ip_address)
        (response.location.latitude, response.location.longitude, response.country.iso_code)
        nearest_region = None
        minimum_distance = float("inf")
        for region, (latitude, longitude) in available_regions.items():
            distance = _compute_haversine_distance(response.location.latitude, response.location.longitude, latitude, longitude)
            if distance < minimum_distance:
                minimum_distance = distance
                nearest_region = region
        return nearest_region
    except Exception:
        return default_region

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

def map_floorplan_to_multipage_elevation(credentials, client_ip_address, pdf_path):
    vertex_ai_client, vertex_ai_generation_config, is_cached = load_vertex_ai_client(
        credentials,
        client_ip_address,
        prompts=[FLOORPLAN_TO_MULTIPAGE_ELEVATION_MAPPER]
    )
    with open(pdf_path, "rb") as f:
        bytes_pdf = f.read()
    reader = PdfReader(BytesIO(bytes_pdf))
    pages = list()

    for index, page in enumerate(reader.pages):
        writer = PdfWriter()
        writer.add_page(page)

        buffer = BytesIO()
        writer.write(buffer)

        pages.append({
            "page_number": index,
            "bytes": buffer.getvalue()
        })

    parts = list()
    for page in pages:
        parts.append(Part.from_text(f"PAGE: {page["page_number"]}"))
        parts.append(Part.from_data(page["bytes"], mime_type="application/pdf"))
    query = Content(role="user", parts=parts)

    try:
        if is_cached:
            _, elevation_map = phoenix_call(
                lambda feedback_prompt, temperature: vertex_ai_client.generate_content(
                    contents=[feedback_prompt, query] if feedback_prompt else [query],
                    generation_config={**vertex_ai_generation_config, "temperature": temperature},
                ),
                max_retry=credentials["VertexAI"]["llm"]["max_retry"],
                pydantic_model=FloorplanToMultipageElevationMapperResponse,
            )
        else:
            _, elevation_map = phoenix_call(
                lambda feedback_prompt, temperature: vertex_ai_client(FLOORPLAN_TO_MULTIPAGE_ELEVATION_MAPPER).generate_content(
                    contents=[feedback_prompt, query] if feedback_prompt else [query],
                    generation_config={**vertex_ai_generation_config, "temperature": temperature},
                ),
                max_retry=credentials["VertexAI"]["llm"]["max_retry"],
                pydantic_model=FloorplanToMultipageElevationMapperResponse,
            )
    except Exception as e:
        logging.warning(f"SYSTEM: Floor Plan to Multi-page Elevation mapping has failed: {e}")
        elevation_map = dict()

    return elevation_map

def load_elevation_map(elevation_map, page_number):
    page_numbers = list()
    for group in elevation_map["floorplan_groups"]:
        if group["floorplan_page"] == page_number:
            page_numbers = [elevation_page["page_number"] for elevation_page in group["elevation_pages"]]
            return page_numbers
    return page_numbers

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

    Behavior is gated by USE_INHOUSE_CLASSIFIER (default "true" — dev
    deploy: in-house classifier is on out of the box; set env var to "false"
    to fall back to Gemini).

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

def _classify_plan_gemini(
    credentials,
    client_ip_address,
    plan_paths,
    page_batch,
    vertex_ai_client=None,
    vertex_ai_generation_config=None,
    is_cached=None
):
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

    return plan_types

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

def page_to_svg(
    floor_plan_path="/tmp/floor_plan.png",
    pdf_path="/tmp/scaled_floor_plan.pdf",
    svg_path="/tmp/scaled_floor_plan.svg",
):
    canvas = Image.open(floor_plan_path)
    if canvas.mode != "RGB":
        canvas = canvas.convert("RGB")

    canvas.save(pdf_path, save_all=True)

    subprocess.run(
        ["pdftocairo", "-svg", pdf_path, svg_path],
        check=True
    )
    tree = ET.parse(svg_path)
    root = tree.getroot()
    root.set("width", "100%")
    root.set("height", "100%")
    if not root.get("preserveAspectRatio"):
        root.set("preserveAspectRatio", "xMidYMid meet")
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)

    return Path(svg_path)

def insert_page(
    plan_id,
    user_id,
    project_id,
    page_number,
    extracted,
    bigquery_client,
    credentials,
    plan_type=dict(),
    GCS_URL_page=None,
    GCS_URL_page_thumbnail=None,
    mask_factor=dict(),
    bounding_box_offsets=dict(),
    is_floorplan=None,
):
    GBQ_query = """
    MERGE `drywall_takeoff.pages` t
    USING (
        SELECT
            @plan_id AS plan_id,
            @project_id AS project_id,
            @user_id AS user_id,
            @page_number AS page_number,
            @mask_factor AS mask_factor,
            @bounding_box_offsets AS bounding_box_offsets,
            @source AS source,
            @thumbnail AS thumbnail,
            @plan_type AS plan_type,
            @extracted AS extracted,
            @is_floorplan AS is_floorplan
    ) s
    ON LOWER(t.project_id) = LOWER(s.project_id) AND LOWER(t.plan_id) = LOWER(s.plan_id) AND t.page_number = s.page_number
    WHEN MATCHED THEN
    UPDATE SET
        extracted = s.extracted,
        mask_factor = CASE
            WHEN JSON_VALUE(s.mask_factor, '$.horizontal') IS NOT NULL
            THEN s.mask_factor
            ELSE t.mask_factor
        END,
        bounding_box_offsets = CASE
            WHEN ARRAY_LENGTH(JSON_QUERY_ARRAY(s.bounding_box_offsets, '$')) > 0
            THEN s.bounding_box_offsets
            ELSE t.bounding_box_offsets
        END,
        updated_at = CURRENT_TIMESTAMP()
    WHEN NOT MATCHED THEN
    INSERT (
        plan_id,
        project_id,
        user_id,
        page_number,
        mask_factor,
        bounding_box_offsets,
        source,
        thumbnail,
        plan_type,
        extracted,
        is_floorplan,
        created_at,
        updated_at
    )
    VALUES (
        s.plan_id,
        s.project_id,
        s.user_id,
        s.page_number,
        s.mask_factor,
        s.bounding_box_offsets,
        s.source,
        s.thumbnail,
        s.plan_type,
        s.extracted,
        s.is_floorplan,
        CURRENT_TIMESTAMP(),
        CURRENT_TIMESTAMP()
    );
    """
    job_config = dict(
        query_parameters=[
            bigquery.ScalarQueryParameter("plan_id", "STRING", plan_id),
            bigquery.ScalarQueryParameter("project_id", "STRING", project_id),
            bigquery.ScalarQueryParameter("user_id", "STRING", user_id),
            bigquery.ScalarQueryParameter("page_number", "INT64", page_number),
            bigquery.ScalarQueryParameter("mask_factor", "JSON", mask_factor),
            bigquery.ScalarQueryParameter("bounding_box_offsets", "JSON", bounding_box_offsets),
            bigquery.ScalarQueryParameter("source", "STRING", GCS_URL_page),
            bigquery.ScalarQueryParameter("thumbnail", "STRING", GCS_URL_page_thumbnail),
            bigquery.ScalarQueryParameter("plan_type", "JSON", plan_type),
            bigquery.ScalarQueryParameter("extracted", "BOOL", extracted),
            bigquery.ScalarQueryParameter("is_floorplan", "BOOL", is_floorplan)
        ]
    )

    query_output = bigquery_run(credentials, bigquery_client, GBQ_query, job_config=job_config).result()
    return query_output

def load_drywall_weights(walls_3d_JSON, polygons_JSON, compute_waste_average_standard=False, drywall_templates=None):
    weights_drywall = defaultdict(lambda: 0)
    drywall_count = 0
    waste_factor_total = 0
    for wall in walls_3d_JSON:
        for drywall in wall["surfaces_drywall"]:
            if not drywall["enabled"]:
                continue
            if drywall["type_stacked"]:
                for drywall_type in drywall["type_stacked"]:
                    drywall_template = query_drywall(drywall_type, drywall_templates)
                    if not drywall_template:
                        continue
                    if compute_waste_average_standard:
                        waste_factor_total += float(drywall_template["waste"])
                    drywall_count += 1
                    weights_drywall[drywall_type] += 1
            else:
                drywall_template = query_drywall(drywall["type"], drywall_templates)
                if not drywall_template:
                    continue
                if compute_waste_average_standard:
                    waste_factor_total += float(drywall_template["waste"])
                drywall_count += 1
                weights_drywall[drywall["type"]] += 1
    for polygon in polygons_JSON:
        if not polygon["surface_drywall"]["enabled"] or polygon["surface_drywall"]["type"] == "DISABLED":
            continue
        drywall_template = query_drywall(polygon["surface_drywall"]["type"], drywall_templates)
        if not drywall_template:
            continue
        if compute_waste_average_standard:
            waste_factor_total += float(drywall_template["waste"])
        drywall_count += 1
        weights_drywall[polygon["surface_drywall"]["type"]] += 1
    for drywall_type in weights_drywall.keys():
        weights_drywall[drywall_type] /= drywall_count

    if compute_waste_average_standard:
        waste_average = waste_factor_total / drywall_count
        return weights_drywall, waste_average, drywall_count
    return weights_drywall, drywall_count
