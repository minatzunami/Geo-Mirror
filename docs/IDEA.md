# IDEA

This document captures high-level implementation intent so Codex can execute tasks with minimal ambiguity.

## 1) Product Intent

Geo-Mirror compares historical building polygons (from shapefile) with current satellite imagery to surface possible change:
1. Building still matches map polygon.
2. Building changed size/shape.
3. Building may be missing or newly expanded.

The current direction is dataset-key driven: each upload becomes a persisted dataset, frontend switches context through `dataset_key`, and polygon workflows remain GeoJSON-first for frontend manipulation.

## 2) Core Inputs and Outputs

Inputs:
1. Zipped shapefile (`.zip`) containing at least one `.shp` dataset.
2. Dataset selector (`dataset_key`) returned by upload flow.
3. Building selector by index (`building_idx`) or by coordinates (`latitude`, `longitude`).
4. Google Maps Static API key (`GSV_APIKEY` or `GOOGLE_MAPS_API_KEY`).

Outputs:
1. Upload result with deterministic `dataset_key` (SHA-256).
2. Dataset list payload for side-panel rendering.
3. Building centroid list as JSON (dataset-scoped).
4. Raw satellite tile as PNG (dataset-scoped).
5. GeoJSON polygon comparison payload with IoU/SAM score/area metrics (dataset-scoped).
6. Filtered building map where key is building id (JSON string) and value is polygon GeoJSON Feature (dataset-scoped).

## 3) High-Level Flow

```text
Upload shapefile zip
-> compute SHA-256 hash -> dataset_key
-> ingest shapefile to persistent dataset store
-> persist dataset cache snapshot
-> return dataset_key to frontend

Frontend side-panel selects a dataset:
-> frontend sends dataset_key with each data request
-> backend resolves dataset-scoped state

For a building request in that dataset:
-> resolve building polygon + centroid by dataset_key + building_idx
-> fetch satellite tile around centroid
-> sample positive and negative prompts from polygon geometry
-> run SAM segmentation
-> convert SAM mask to polygon
-> compare SAM polygon vs shapefile polygon
-> build GeoJSON features + metrics
-> return map-ready geometry response
```

## 4) Architecture-Oriented Component Plan

The implementation should be organized around clear component boundaries:

1. API Layer
- Responsibility: request parsing, response shaping, status codes.
- Current files: `backend/apps/app.py`, `backend/apps/api/service.py`.

2. Dataset Registry Layer
- Responsibility: persist upload metadata, deterministic `dataset_key`, and dataset status for side-panel retrieval.
- Current file ownership target: `backend/apps/api/service.py` with DB adapter module (to be extracted).

3. Dataset Ingestion Layer
- Responsibility: unzip, validate, load shapefile, normalize CRS, and persist dataset-scoped geometry/cache.
- Current file: `backend/services/shapefile.py`.

4. Imagery Layer
- Responsibility: satellite retrieval and tile bounds computation.
- Current file: `backend/satellite/fetch_satellite.py`.

5. Segmentation Layer
- Responsibility: prompt generation, SAM inference, mask-to-polygon conversion.
- Current file: `backend/satellite/compare_example.py` (shared utility functions).

6. Polygon Response Layer
- Responsibility: assemble shapefile + segmented polygons into one GeoJSON payload with metrics.
- Current file ownership target: `backend/apps/api/service.py` with geometry helpers in `backend/satellite/compare_example.py`.

7. Spatial Filter Layer
- Responsibility: evaluate numeric range filters and roof-color exact match, then return building-feature map.
- Current file ownership target: `backend/apps/api/service.py`.
- Context data dependency: road/water/forest context geometries (source pluggable in V0).

## 5) Request Lifecycle Contracts (Architecture View)

### 5.1 Upload Lifecycle

```pseudo
POST /api/upload-zip
  validate extension == .zip
  persist upload to temp file
  compute dataset_key = sha256(zip_bytes)
  if dataset_key exists
    return {dataset_key, status, created_new=false}
  ingest new dataset
  unzip archive
  locate first .shp
  load GeoDataFrame
  normalize to EPSG:4326
  persist dataset metadata + geometry rows by dataset_key
  persist dataset-scoped cache seed values
  cleanup temp artifacts
  return {dataset_key, status="ready", created_new=true}
```

### 5.2 Dataset Catalog Lifecycle

```pseudo
GET /api/datasets
  query dataset registry ordered by created_at desc
  return [{dataset_key, filename, status, building_total, created_at}, ...]
```

### 5.3 Building Discovery Lifecycle

```pseudo
GET /api/buildings?dataset_key=...
  resolve dataset by dataset_key and assert status == ready
  for each geometry row
    compute centroid (lat/lon)
    return {index, latitude, longitude}
```

### 5.4 Satellite Image Lifecycle

```pseudo
GET /api/image?dataset_key=...&building_idx=...
  resolve dataset by dataset_key and assert status == ready
  resolve building row
  fetch satellite tile at centroid
  return image/png + lat/lon/bounds headers
```

### 5.5 Segmentation Lifecycle

```pseudo
GET /api/segment/byId?dataset_key=...&building_idx=...
  resolve dataset by dataset_key and assert status == ready
  resolve building polygon + centroid
  fetch tile + map bounds
  project polygon geo <-> pixel
  sample positive/negative prompts
  lazy-load SAM model into cache if needed
  run segmentation and pick best mask
  convert mask -> polygon (fallback to bbox when empty)
  compute IoU + area deltas
  return application/geo+json with both polygons + metrics
```

### 5.6 Nearest-Building Lifecycle

```pseudo
GET /api/segment/byCoords?dataset_key=...&latitude=...&longitude=...
  resolve dataset by dataset_key and assert status == ready
  find nearest building by centroid squared distance
  delegate to polygon comparison lifecycle for that building
```

### 5.7 Spatial Filter Lifecycle

```pseudo
GET /api/filter-buildings?dataset_key=...&area_min_m2=...&area_max_m2=...&near_road_min_m=...&near_road_max_m=...&roof_color=...&near_water_min_m=...&near_water_max_m=...&near_forest_min_m=...&near_forest_max_m=...
  resolve dataset by dataset_key and assert status == ready
  parse optional filters
  apply defaults (min=0, max=+infinity when missing)
  validate ranges (min <= max)
  load road/water/forest context geometries
  for each building
    compute area_m2
    compute nearest distance to each context layer in meters
    evaluate roof color exact match if provided
    include only if all active predicates pass (AND logic)
  return {
    buildings: {
      "<building_idx>": GeoJSON Feature
    },
    total: count
  }
```

## 6) Data and Type Boundaries

1. HTTP Boundary
- Query params are parsed into `int`/`float` plus `dataset_key` string.
- Upload arrives as `multipart/form-data`.

2. Dataset Boundary
- Raw shapefile data becomes canonical `GeoDataFrame` in EPSG:4326 and is persisted under `dataset_key`.

3. Geometry Boundary
- Geographic polygon: lon/lat coordinates.
- Raster polygon: pixel coordinates on tile image.
- Bidirectional conversion must be explicit and deterministic.

4. Output Boundary
- JSON endpoints: plain object payloads.
- Imagery endpoint: PNG binary payload.
- Polygon endpoints: GeoJSON payload with geometry + metrics.
- Filter endpoint: JSON object map (`building_id_string -> GeoJSON Feature`) + total.

## 7) State and Lifecycle Model

1. Shared state keys
- `state.sam_model`: cached segmentation model bundle.
- `state.open_geos_model`: cached OpenGeos predictor.
- DB-backed dataset registry and dataset-state rows keyed by `dataset_key`.
- Optional context caches for roads/water/forest layers (can be dataset-scoped).

2. Lifecycle expectations
- Startup: in-process model cache is empty; persisted datasets remain available.
- After upload processing: new dataset row exists with `status=ready`.
- First segmentation request: SAM loaded and cached.
- Shutdown: clear in-process model cache only; dataset registry persists.

3. Concurrency notes
- Upload and read operations can overlap.
- Dataset status transitions should be explicit (`processing -> ready -> failed`).
- Side-panel switching is purely by `dataset_key`; no global mutable "active file" pointer.

## 8) Failure and Recovery Model

1. Precondition failures
- Missing/invalid `dataset_key` -> `400`.
- Unknown `dataset_key` -> `404`.
- Missing building index -> `404`.

2. Processing failures
- Upstream image/model/runtime failures -> `500`.
- Filter validation failures (invalid range inputs) -> `400`.

3. Fallback policy
- Empty SAM mask falls back to shapefile bbox polygon.

4. Cleanup policy
- Temporary upload directories are removed after background processing.

## 9) Non-Functional Architecture Expectations

1. Correctness first
- Geo/pixel transforms and metric math are prioritized over throughput.

2. Predictability
- Contracts (headers, status codes, endpoint names) should remain stable.

3. Performance baseline
- First segmentation call can be slower due to model warm-up.
- Subsequent calls reuse in-memory model cache.

4. Explainability
- Geometry output and numeric metrics must always be aligned.

## 10) Architecture Evolution Targets

1. Add explicit dataset detail endpoint (`/api/datasets/{dataset_key}`) including health/status.
2. Add typed response models and versioned contract (`/api/v1`).
3. Keep `/api/debug/segment/byId` and `/api/debug/segmet/byCoords` as optional debug image endpoints and move frontend to `/api/segment/*`.
4. Add observability (timings, error classes, model-load metrics).
5. Add context-layer cache lifecycle for filtering pipeline.
6. Add retention policy for old datasets (TTL or manual delete endpoint).

## 11) Codex Handoff Guidance

When using this file to drive implementation:
1. Treat sections 4-10 as architecture intent, not strict API schema.
2. Keep endpoint behavior aligned with `docs/CONTRACT.md`.
3. If architecture decisions change, update this file and `docs/ARCHITECTURE.md` together.
