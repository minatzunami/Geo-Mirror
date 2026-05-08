# ARCHITECTURE

This document explains how the current backend is implemented, file by file, and how requests flow through the system.

## 1) System Overview

Single FastAPI service with persistence-backed dataset registry and in-process model caches.

Main runtime components:
1. API application and CORS setup.
2. API router and endpoint handlers.
3. Dataset registry and dataset-state persistence.
4. Shapefile ingestion service.
5. Satellite fetch module (Google Static Maps API).
6. SAM segmentation and polygon-comparison pipeline.
7. Spatial filtering pipeline (area/radius/roof-color predicates).

## 2) Module Map

`backend/apps/app.py`
- Builds FastAPI app.
- Registers lifespan and CORS.
- Includes API router.

`backend/apps/api/service.py`
- Defines `/api/*` endpoints.
- Holds shared `_state` cache for model objects (SAM/OpenGeos).
- Implements upload processing, dataset-key orchestration, and polygon comparison request orchestration.
- Implements filter endpoint orchestration and response shaping.

`backend/services/db.py` (planned extraction)
- Manages SQLite/SQLAlchemy access for dataset metadata and dataset cache rows.
- Resolves dataset by `dataset_key` for downstream handlers.

`backend/services/shapefile.py`
- Unzips archive.
- Locates first `.shp` file.
- Loads shapefile into GeoDataFrame.

`backend/satellite/fetch_satellite.py`
- Loads Google API key.
- Fetches satellite tile for center coordinate.
- Computes tile bounds in WGS-84.

`backend/satellite/compare_example.py`
- Provides segmentation primitives used by API:
  - point sampling (interior/exterior)
  - SAM model loading and inference
  - mask-to-polygon conversion
  - area approximation and panel rendering

## 3) Request Lifecycle

## 3.1 App Lifecycle

```text
create_app()
-> FastAPI(title="Geo-Mirror API", version="1.0.0")
-> add CORS middleware
-> include geo_mirror_router

service_lifespan()
-> on shutdown: clear in-process model cache (_state["sam_model"], _state["open_geos_model"])
```

## 3.2 Upload Lifecycle (`POST /api/upload-zip`)

```text
HTTP upload received
-> validate .zip extension
-> save to temporary directory
-> compute dataset_key = sha256(zip bytes)
-> if dataset already exists: return existing dataset_key
-> ingest dataset:
-> unzip archive
-> load shapefile into GeoDataFrame
-> reproject to EPSG:4326
-> persist dataset metadata + geometry rows + cache seed values
-> delete temp directory
-> return {dataset_key, status, created_new}
```

## 3.3 Dataset Catalog Lifecycle (`GET /api/datasets`)

```text
query dataset registry
-> order by created_at desc
-> return lightweight metadata list for side panel
```

## 3.4 Building List Lifecycle (`GET /api/buildings`)

```text
resolve dataset by dataset_key
-> ensure status == ready
-> load dataset geometry
-> for each row: compute centroid
-> emit index + lat + lon
-> return JSON array + total
```

## 3.5 Polygon Comparison Lifecycle (`/api/segment/byId` and `/api/segment/byCoords`)

```text
resolve dataset by dataset_key
-> ensure status == ready
resolve target building
-> fetch satellite tile + geographic bounds
-> convert shapefile polygon lon/lat to tile pixel coordinates
-> sample positive and negative prompts from shapefile polygon
-> load SAM model from cache or cold-load once
-> run SAM and get best mask
-> mask -> polygon -> geographic polygon
-> compute IoU and area metrics
-> assemble GeoJSON features (shapefile + segmented)
-> return application/geo+json with metrics in body
```

Transition note:
- Legacy debug endpoints `/api/debug/segment/byId` and `/api/debug/segmet/byCoords` may continue returning 4-panel PNG until migration completes.

## 3.6 Spatial Filter Lifecycle (`GET /api/filter-buildings`)

```text
resolve dataset by dataset_key
-> ensure status == ready
-> parse optional numeric ranges and roof_color
-> apply defaults (min=0, max=+infinity when omitted)
-> validate ranges (min <= max)
-> load contextual layers (road, water, forest)
-> for each building:
   -> compute area m²
   -> compute nearest distance to each context layer in meters
   -> evaluate roof color exact match (if provided)
   -> keep only if all active predicates pass (AND)
-> return JSON map: building_id_string -> GeoJSON Feature, plus total
```

## 4) Data and Type Boundaries

Boundary A: HTTP input -> Python types
1. Query params: FastAPI casts to `int`/`float` plus `dataset_key` string.
2. Upload: `UploadFile` stream written to temp zip path.

Boundary B: Shapefile -> GeoDataFrame
1. First `.shp` discovered under extracted tree is loaded.
2. Data normalized to EPSG:4326, then persisted under `dataset_key`.

Boundary C: Geospatial -> Pixel
1. `lonlat_to_px` maps WGS-84 coords into image pixel frame.
2. `px_to_lonlat` maps inferred polygon back to geographic coords.

Boundary D: Inference -> GeoJSON Response
1. SAM outputs mask and IoU scores.
2. Best mask converted to polygon and compared to ground truth.
3. GeoJSON payload contains both polygons and comparison metrics.

Boundary E: Filter Inputs -> Predicate Engine
1. Query values parsed to float/string types.
2. Range defaults and validation applied before evaluation.
3. Distances computed in projected CRS (meters), not degree-space.

## 5) State, Concurrency, and Caching

Shared mutable state:
- `_state["sam_model"]` (loaded once, reused)
- `_state["open_geos_model"]` (loaded once, reused)
- persistent dataset registry/cache keyed by `dataset_key`
- optional caches for contextual layers (road/water/forest)

Current behavior:
1. Upload creates (or deduplicates to) a dataset key instead of replacing global dataset state.
2. Geometry/state needed for requests is dataset-scoped and loaded by `dataset_key`.
3. Model caches are process-local; persistence is database-backed.

## 6) Error Handling Model

1. Endpoint precondition failures: `HTTPException(400/404/409)`.
2. Processing failures: `HTTPException(500)` with string detail.
3. Background upload processing logs errors and cleans temp data.
4. Segmentation includes fallback polygon if SAM mask is empty.
5. Filter endpoint returns `400` for invalid ranges and `500` for context/data failures.

## 7) External Dependencies and Integration Points

External systems:
1. Google Maps Static API for raster imagery.
2. Hugging Face model loading for SAM.

Library stack (core):
1. FastAPI + Uvicorn.
2. GeoPandas + Shapely.
3. NumPy + PIL + OpenCV.
4. Transformers + Torch.

Environment contract:
- `GSV_APIKEY` or `GOOGLE_MAPS_API_KEY` must exist for satellite fetch.

## 8) Architecture Risks (Current)

1. Dataset geometry persistence format can become large without pruning/compression.
2. No delete/retention policy yet for stale dataset records.
3. Nearest-building strategy uses flat squared lat/lon distance.
4. Area calculation is approximate in degree-space conversion.
5. Potential heavy memory/latency costs on first model load.
6. Filter quality depends on context-layer quality and CRS correctness.

## 9) Evolution Path

1. Add `UploadJob` entity and status endpoint.
2. Add explicit response models (Pydantic) for strict schema enforcement.
3. Add and stabilize GeoJSON polygon endpoints, keep PNG endpoints as debug-only.
4. Add observability (timings, model-load metrics, error classes).
5. Add persistent and refreshable context-layer caches for filtering.
6. Add dataset retention/delete APIs and maintenance jobs.

## 10) Codex Implementation Rules

When changing implementation details:
1. Update this document if request flow, state model, or module ownership changes.
2. Keep file-level ownership sections aligned with actual code paths.
3. Link API behavior changes back to `docs/CONTRACT.md` in the same PR.
