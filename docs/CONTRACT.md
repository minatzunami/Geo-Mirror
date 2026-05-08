# API Contracts

This document defines the backend contract per feature so Codex can implement changes without ambiguity.

## Global API Basis

### Base Prefix

- All endpoints are mounted under: `/api`

### Response Shapes (Current + Planned)

- JSON endpoints return plain JSON objects (no common `status/data/message` envelope yet).
- Imagery endpoint (`/api/image`) returns `image/png` bytes with metadata in response headers.
- Polygon comparison endpoints return `application/geo+json` payloads.
- Error shape (FastAPI default):

```json
{
  "detail": "Error message"
}
```

### Runtime State Contract

- Backend is dataset-aware and persistence-backed.
- Persistent state stores:
  - `datasets`: one row per uploaded dataset (metadata + hash key + processing status)
  - `dataset_state_cache`: per-dataset cached state values required by API workflows
- In-process cache remains for heavy model objects:
  - `_state["sam_model"]`: cached SAM tuple `(model, processor, device)`

Implications:
1. Upload returns a stable `dataset_key` used by downstream endpoints.
2. Frontend side-panel switching is done by sending `dataset_key` for subsequent requests.
3. Process restart should keep dataset records (DB-backed) while model cache can cold-start again.

### Core Data Types

- `DatasetKey`: lowercase SHA-256 hex string, length `64`
- `DatasetStatus`: `processing` | `ready` | `failed`
- `Latitude`: `float` (WGS-84 degrees)
- `Longitude`: `float` (WGS-84 degrees)
- `BuildingIndex`: `int` (GeoDataFrame index)
- `IoU`: `float` in range `[0, 1]`
- `AreaM2`: `float` (square meters)

---

## Feature 1: Shapefile Upload and Dataset Registration

### Purpose

Accept a zipped shapefile, ingest it into persistent storage, and return a stable `dataset_key` for all subsequent endpoints.

### Primary Endpoint

- Method: `POST`
- Path: `/api/upload-zip`

### Request Contract

- Content-Type: `multipart/form-data`
- Required form field:
  - `file`: uploaded zip archive

Validation rules:
1. Filename must end with `.zip`.
2. Archive must contain at least one `.shp` file (validated during ingestion).

### Success Response

- Status: `200 OK`
- Body type: `application/json`
- Schema:

```json
{
  "message": "File uploaded successfully",
  "filename": "onahama.zip",
  "dataset_key": "f5a0c8b5d9f6e8f1a7c12e9b8f7e6a5c4d3b2a1908f7e6d5c4b3a2910f1e2d3c",
  "status": "ready",
  "created_new": true
}
```

### Error Responses

- `400 Bad Request`: file extension is not `.zip`.
- `500 Internal Server Error`: file write/upload/ingestion handling failed.

### Processing Contract (Server-Side)

1. Save upload to temporary directory.
2. Compute deterministic `dataset_key` from zip bytes using SHA-256.
3. If an identical dataset already exists, return existing `dataset_key` (`created_new=false`).
4. Otherwise ingest:
   - unzip archive
   - locate first `.shp`
   - load GeoDataFrame
   - reproject to EPSG:4326
   - persist metadata + normalized geometries under `dataset_key`
   - persist per-dataset cache seed values in `dataset_state_cache`
5. Cleanup temp directory after processing.

### Data Rules

- Upload no longer replaces a single global active dataset.
- Multiple uploaded datasets can coexist and are independently addressable by `dataset_key`.

### Breaking Change

- Prior single-dataset activation behavior is deprecated.
- Frontend must use returned `dataset_key` to reference a specific dataset for downstream API calls.

---

## Feature 1A: Dataset Catalog (Side-Panel Support)

### Purpose

Return uploaded datasets so frontend can render a selectable side panel and switch by `dataset_key`.

### Endpoint

- Method: `GET`
- Path: `/api/datasets`

### Query Parameters

- None.

### Success Response

- Status: `200 OK`
- Body type: `application/json`
- Schema:

```json
{
  "datasets": [
    {
      "dataset_key": "f5a0c8b5d9f6e8f1a7c12e9b8f7e6a5c4d3b2a1908f7e6d5c4b3a2910f1e2d3c",
      "filename": "onahama.zip",
      "status": "ready",
      "building_total": 1241,
      "created_at": "2026-04-02T08:15:00Z"
    }
  ],
  "total": 1
}
```

### Processing Contract (Server-Side)

1. Query dataset registry ordered by most-recent upload first.
2. Return metadata fields needed for frontend selection.
3. Do not include heavy geometry payloads in list response.

---

## Feature 2: Building Index Discovery

### Purpose

Return all buildings from a selected dataset as centroid references (`index`, `latitude`, `longitude`).

### Endpoint

- Method: `GET`
- Path: `/api/buildings`

### Query Parameters

- `dataset_key` (required): SHA-256 dataset key returned by `/api/upload-zip`

### Success Response

- Status: `200 OK`
- Body type: `application/json`
- Schema:

```json
{
  "buildings": [
    {
      "index": 824,
      "latitude": 36.9390123,
      "longitude": 140.9120345
    }
  ],
  "total": 1
}
```

### Error Responses

- `400 Bad Request`: `dataset_key` missing or malformed.
- `404 Not Found`: dataset does not exist.
- `409 Conflict`: dataset exists but is not `ready` yet.

### Data Rules

1. `index` is the dataset-local GeoDataFrame row index and is used by other endpoints.
2. Coordinates are centroid values in WGS-84.
3. Output order follows GeoDataFrame iteration/index order.

### Processing Contract (Server-Side)

1. Resolve dataset record by `dataset_key` and ensure status is `ready`.
2. Load dataset geometry from persistence/cache.
3. Iterate rows.
4. Compute centroid per row.
5. Return list + total.

### Breaking Change

- `dataset_key` is now required.

---

## Feature 3: Satellite Tile Retrieval by Building Index

### Purpose

Return one satellite tile centered at the selected building centroid.

### Endpoint

- Method: `GET`
- Path: `/api/image`

### Query Parameters

- `dataset_key` (required): SHA-256 dataset key returned by `/api/upload-zip`
- `building_idx` (required): integer building index from `/api/buildings`

### Success Response

- Status: `200 OK`
- Body type: `image/png`
- Body: raw PNG bytes
- Response headers:
  - `X-Latitude`: centroid latitude used for tile fetch
  - `X-Longitude`: centroid longitude used for tile fetch
  - `X-Bounds`: `min_lon,min_lat,max_lon,max_lat`

### Error Responses

- `400 Bad Request`: `dataset_key` missing/malformed.
- `404 Not Found`: dataset not found or `building_idx` does not exist in selected dataset.
- `409 Conflict`: dataset exists but is not `ready`.
- `500 Internal Server Error`: satellite fetch failure.

### Processing Contract (Server-Side)

1. Resolve dataset by `dataset_key`.
2. Resolve target row by `building_idx` within that dataset.
3. Read centroid lat/lon.
4. Fetch tile via Google Static Maps helper.
5. Serialize image to PNG bytes.
6. Return bytes + coordinate metadata headers.

### Breaking Change

- `dataset_key` is now required.

### External Dependency Contract

- Requires `GSV_APIKEY` or `GOOGLE_MAPS_API_KEY` in env/.env.

---

## Feature 4: Polygon Comparison by Building Index (GeoJSON)

### Purpose

Run SAM segmentation for a specific building and return GeoJSON geometry for:
1. Shapefile polygon (ground truth).
2. Satellite-derived polygon (SAM output).

### Endpoint

- Method: `GET`
- Path: `/api/segment/byId`

### Query Parameters

- `dataset_key` (required): SHA-256 dataset key returned by `/api/upload-zip`
- `building_idx` (required): integer building index from `/api/buildings`

### Success Response

- Status: `200 OK`
- Body type: `application/geo+json`
- Body contract (normative):
  - `type` must be `FeatureCollection`.
  - `features` must contain:
    - one feature with `properties.source = "shapefile"`
    - one feature with `properties.source = "satellite_segmentation"`
  - each feature must include:
    - `type = "Feature"`
    - `properties.building_idx` (integer)
    - `geometry.type = "Polygon"`
    - `geometry.coordinates` (valid GeoJSON polygon ring coordinates, `[lon, lat]`, closed ring)
  - `metrics` object must include:
    - `iou`
    - `shapefile_area_m2`
    - `segmented_area_m2`

Example (non-normative, illustrative only):

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {
        "source": "shapefile",
        "building_idx": 824,
        "area_m2": 123.4
      },
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [103.8518, 1.2903],
            [103.8521, 1.2903],
            [103.8521, 1.2906],
            [103.8518, 1.2906],
            [103.8518, 1.2903]
          ]
        ]
      }
    },
    {
      "type": "Feature",
      "properties": {
        "source": "satellite_segmentation",
        "building_idx": 824,
        "area_m2": 120.1,
        "sam_score": 0.93
      },
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [103.85185, 1.29032],
            [103.85207, 1.29032],
            [103.85207, 1.29057],
            [103.85185, 1.29057],
            [103.85185, 1.29032]
          ]
        ]
      }
    }
  ],
  "metrics": {
    "iou": 0.81,
    "shapefile_area_m2": 123.4,
    "segmented_area_m2": 120.1
  }
}
```

### Error Responses

- `400 Bad Request`: `dataset_key` missing/malformed.
- `404 Not Found`: dataset not found or `building_idx` not in selected dataset.
- `409 Conflict`: dataset exists but is not `ready`.
- `500 Internal Server Error`: segmentation pipeline failed.

### Prompting and Segmentation Rules

1. Positive prompts sampled from interior of shapefile polygon.
2. Negative prompts sampled from exterior ring near polygon boundary.
3. SAM model id: `facebook/sam-vit-base`.
4. SAM model is lazily loaded and cached in `_state["sam_model"]`.

### Geometry and Metrics Rules

1. Satellite fetch uses `zoom=19`, `size=640`.
2. SAM mask is converted to polygon.
3. If mask polygon is empty, fallback polygon is shapefile bounding box.
4. IoU computed as polygon intersection/union in geographic space.
5. Areas reported in approximate m² conversion.

### Processing Contract (Server-Side)

1. Resolve dataset by `dataset_key`.
2. Resolve building polygon and centroid.
3. Fetch satellite tile and bounds.
4. Convert polygon lon/lat to pixel coordinates.
5. Sample positive/negative prompts.
6. Run SAM inference and choose best mask by score.
7. Convert mask to geographic polygon.
8. Compute IoU and area metrics.
9. Build GeoJSON feature collection + metrics.
10. Return `application/geo+json`.

### Breaking Change

- `dataset_key` is now required.

### Legacy Compatibility (Transition)

- Debug endpoint `/api/debug/segment/byId` returns debug PNG during migration.
- Frontend should consume `/api/segment/byId` for map interaction workflows.

---

## Feature 5: Polygon Comparison by Coordinates (GeoJSON)

### Purpose

Find nearest building to provided coordinates and return the same GeoJSON polygon-comparison payload as Feature 4.

### Endpoint

- Method: `GET`
- Path: `/api/segment/byCoords`

### Query Parameters

- `dataset_key` (required): SHA-256 dataset key returned by `/api/upload-zip`
- `latitude` (required): float
- `longitude` (required): float

### Success Response

- Status: `200 OK`
- Body type: `application/geo+json`
- Body: same schema as `/api/segment/byId`

### Error Responses

- `400 Bad Request`: `dataset_key` missing/malformed.
- `404 Not Found`: dataset not found.
- `409 Conflict`: dataset exists but is not `ready`.
- `500 Internal Server Error`: segmentation pipeline failed.

### Nearest-Match Rule

- Nearest building is selected by minimizing squared Euclidean centroid distance in lat/lon:

`(centroid_lat - latitude)^2 + (centroid_lon - longitude)^2`

### Processing Contract (Server-Side)

1. Compute centroid distance for each building in selected dataset.
2. Select nearest `building_idx`.
3. Execute Feature 4 polygon-comparison pipeline using selected index.
4. Return same output contract.

### Breaking Change

- `dataset_key` is now required.

### Legacy Compatibility (Transition)

- Debug endpoint `/api/debug/segmet/byCoords` returns debug PNG during migration.
- Frontend should consume `/api/segment/byCoords` for map interaction workflows.

---

## Feature 6: CORS and Browser Header Visibility

### Purpose

Define what browser clients can access cross-origin.

### CORS Contract

Configured middleware:
- `allow_origins=["*"]`
- `allow_methods=["*"]`
- `allow_headers=["*"]`

Exposed headers contract:
- Current debug/image endpoints expose:
  - `X-IoU`
  - `X-SAM-Score`
  - `X-Shapefile-Area-m2`
  - `X-SAM-Area-m2`
- Planned polygon endpoints should not require metric headers (metrics live in GeoJSON body).

Note:
- Segment endpoints are GeoJSON-first and should place comparison metrics in the JSON body.
- Legacy debug image endpoints may still use metric headers during transition.

---

## Backward Compatibility Notes

1. No `/api/v1` namespace yet; current stable prefix is `/api`.
2. No response envelope (`status/data/message`) yet.
3. Existing clients should treat JSON responses as direct payload objects.
4. `/api/debug/*` endpoints are legacy debug endpoints; `/api/segment/*` endpoints are frontend-facing.
5. Dataset-scoped endpoints now require `dataset_key`; single-global-dataset clients must migrate.

## Contract Update Rules

When backend behavior changes:
1. Update this file in the same PR.
2. Update feature section(s) only; do not silently alter unrelated feature contracts.
3. If introducing breaking changes, add explicit `Breaking Change` subsection under affected feature.

---

## Feature 7: Building Spatial Filter

### Purpose

Filter buildings with explicit numeric ranges and exact roof-color matching, then return matched building polygons in GeoJSON keyed by building id.

### Endpoint

- Method: `GET`
- Path: `/api/filter-buildings`

### Query Parameters

`dataset_key` is required. All other query parameters are optional.

- `dataset_key`: `DatasetKey` (required)
- `area_min_m2`: `float` (default `0`)
- `area_max_m2`: `float` (default `+infinity`)
- `near_road_min_m`: `float` (default `0`)
- `near_road_max_m`: `float` (default `+infinity`)
- `roof_color`: `string` (exact match)
- `near_water_min_m`: `float` (default `0`)
- `near_water_max_m`: `float` (default `+infinity`)
- `near_forest_min_m`: `float` (default `0`)
- `near_forest_max_m`: `float` (default `+infinity`)

Distance units are meters.

### Filter Combination Rule

- Filters are combined with logical `AND`.
- A building must satisfy every active filter to be included.
- If a filter is omitted, it does not restrict output (uses default extremum bounds).
- If all filters are omitted, return all buildings from selected dataset.

### Success Response

- Status: `200 OK`
- Body type: `application/json`
- Schema:

```json
{
  "buildings": {
    "824": {
      "type": "Feature",
      "properties": {
        "building_idx": 824
      },
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [140.9118, 36.9389],
            [140.9122, 36.9389],
            [140.9122, 36.9392],
            [140.9118, 36.9392],
            [140.9118, 36.9389]
          ]
        ]
      }
    }
  },
  "total": 1
}
```

### Error Responses

- `400 Bad Request`: `dataset_key` missing/malformed, or invalid range input (`min > max`, negative values).
- `404 Not Found`: dataset not found.
- `409 Conflict`: dataset exists but is not `ready`.
- `500 Internal Server Error`: filtering pipeline failed.

### Response Field Rules

- `buildings`: object map where:
  - key is building id serialized as JSON string (for example `"824"`).
  - value is GeoJSON `Feature` containing polygon geometry for that building.
- `properties.building_idx` remains integer for typed frontend/backend logic.
- `total`: number of matched buildings.

Note:
- JSON object keys cannot be numeric type; they are serialized as strings by JSON spec.

### Matching Rules

1. `area_*_m2` applies to building area in square meters.
2. `near_road_*_m`, `near_water_*_m`, `near_forest_*_m` apply to nearest distance from building geometry to corresponding context geometry.
3. `roof_color` is exact match string (no fuzzy matching).

### Processing Contract (Server-Side)

1. Resolve dataset by `dataset_key` and ensure status is `ready`.
2. Parse and normalize query params, applying default bounds.
3. Validate all min/max ranges (`min <= max`, no negative area/distance).
4. Load contextual geometries for road, water, and forest layers.
5. For each building:
   - compute area in m².
   - compute nearest distance to road/water/forest in meters.
   - evaluate exact roof-color match when `roof_color` provided.
6. Keep buildings that pass all active filter predicates.
7. Return `buildings` map and `total`.

### Breaking Change

- `dataset_key` is now required.
