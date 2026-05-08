"""Geo-Mirror service endpoints and utilities."""

import io
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import geopandas as gpd
from fastapi import APIRouter, BackgroundTasks, Body, File, HTTPException, Response, UploadFile, status
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from shapely.geometry import MultiPolygon, Point, Polygon

# Add backend directory to path for sibling package imports
_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from satellite.compare_example import (  # noqa: E402
    BAR,
    _area_m2,
    _load_sam,
    _mask_to_polygon,
    _panel_change,
    _panel_satellite,
    _panel_sam,
    _panel_shapefile,
    _sample_exterior_points,
    _sample_interior_points,
    run_sam,
)
from satellite.compare_open_geos import (  # noqa: E402
    _load_open_geos,
    _sample_boundary_interior_points as _sample_boundary_interior_points_open_geos,
    _sample_exterior_points as _sample_exterior_points_open_geos,
    suppress_shadows,
    run_open_geos,
)
from satellite.fetch_satellite import fetch_satellite  # noqa: E402
from services.db import (  # noqa: E402
    count_roof_color_cache,
    delete_dataset_cache,
    get_filter_result_cache,
    get_building_analysis_cache,
    get_dataset_cache,
    get_roof_color_cache,
    get_report_artifact_cache,
    init_db,
    list_building_analysis_cache,
    list_datasets_cache,
    upsert_building_analysis_cache,
    upsert_dataset_cache,
    upsert_filter_result_cache,
    upsert_roof_color_cache,
    upsert_report_artifact_cache,
    upsert_report_run_cache,
)
from services.shapefile import ShapeFileProcessor  # noqa: E402

logger = logging.getLogger(__name__)

geo_mirror_router = APIRouter(prefix="/api", tags=["geo-mirror"])

# Shared application state (populated after shapefile upload)
_state: dict = {
    "dataset_key": None,         # Active dataset key for current in-memory gdf
    "gdf": None,                 # GeoDataFrame (WGS-84) from uploaded shapefile
    "shapefile_name": None,      # Original filename of the uploaded shapefile
    "sam_model": None,           # Cached SAM model tuple (model, processor, device)
    "open_geos_model": None,     # Cached segment-geospatial model
    "open_geos_model_type": None,# Model type for cached segment-geospatial model
    "pending_dataset_keys": set(),      # Upload accepted, background processing not done
    "failed_dataset_errors": {},        # dataset_key -> error text
    "filter_result_cache": {},          # (dataset_key, filter_cache_key) -> response payload
    "proximity_cache": {                # per-dataset in-process intermediate caches
        "road": {},                     # (dataset_key, city, radius, road_types_key) -> set[int]
        "nature": {},                   # (dataset_key, city, radius, nature_types_key) -> set[int]
        "roof": {},                     # (dataset_key, color) -> set[int]
    },
}

_OPEN_GEOS_MODEL_TYPE = "vit_l"
_SAM_MODEL_ID = "facebook/sam-vit-base"
_OPEN_GEOS_MODEL_TYPE = "vit_l"
_SEGMENT_MODEL_NAME = f"open_geos_{_OPEN_GEOS_MODEL_TYPE}"
_SEGMENT_ALGO_VERSION = "v0"

# Finetuned prompt counts (match the tuned run() in compare_open_geos.py)
_BATCH_N_POS      = 30
_BATCH_N_EDGE_POS = 16
_BATCH_N_NEG      = 32
_BATCH_BOX_PAD    = 0.02

# Classification thresholds
_UNCHANGED_THRESHOLD = 0.85
_MODIFIED_THRESHOLD  = 0.10


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _segment_params_hash() -> str:
    """Stable hash of segmentation settings used for cache identity."""
    cfg = {
        "zoom": 19,
        "size": 640,
        "n_pos": _BATCH_N_POS,
        "n_edge_pos": _BATCH_N_EDGE_POS,
        "n_neg": _BATCH_N_NEG,
        "box_pad": _BATCH_BOX_PAD,
        "unchanged_threshold": _UNCHANGED_THRESHOLD,
        "modified_threshold": _MODIFIED_THRESHOLD,
        "open_geos_model_type": _OPEN_GEOS_MODEL_TYPE,
    }
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _report_cache_key(
    *,
    dataset_key: str,
    building_indices: list[int],
    max_buildings: int | None,
    params_hash: str,
) -> str:
    """Deterministic report cache key for one dataset + request/config shape."""
    payload = {
        "cache_version": "v1_report_request_scoped",
        "dataset_key": dataset_key,
        "building_indices": [int(i) for i in building_indices],
        "max_buildings": int(max_buildings) if max_buildings is not None else None,
        "model_name": _SEGMENT_MODEL_NAME,
        "algo_version": _SEGMENT_ALGO_VERSION,
        "params_hash": params_hash,
        "unchanged_threshold": _UNCHANGED_THRESHOLD,
        "modified_threshold": _MODIFIED_THRESHOLD,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _report_download_filename(process_name: str | None, dataset_key: str) -> str:
    """Build a safe download filename like Report_<process_name>.pdf."""
    base = Path(str(process_name or "")).stem.strip()
    base = re.sub(r"\s+", "_", base)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    base = re.sub(r"_+", "_", base).strip("._-")
    if not base:
        base = f"dataset_{dataset_key[:12]}"
    return f"Report_{base}.pdf"


def _stable_float_token(value: float | int | None) -> str:
    if value is None:
        return "none"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    return f"{val:.6f}"


def _filter_cache_key(
    *,
    area_min_m2: float,
    area_max_m2: float,
    near_road_min: float,
    near_road_max: float,
    near_water_min: float,
    near_water_max: float,
    near_forest_min: float,
    near_forest_max: float,
    roof_color: str | None,
    roof_colors: list[str] | None,
    city: str,
) -> str:
    normalized_colors = sorted(
        {str(c).strip().lower() for c in (roof_colors or []) if str(c).strip()}
    )
    payload = {
        "filter_version": "v4_forest_park_and_min_zero_fix",
        "area_min_m2": _stable_float_token(area_min_m2),
        "area_max_m2": _stable_float_token(area_max_m2),
        "near_road_min": _stable_float_token(near_road_min),
        "near_road_max": _stable_float_token(near_road_max),
        "near_water_min": _stable_float_token(near_water_min),
        "near_water_max": _stable_float_token(near_water_max),
        "near_forest_min": _stable_float_token(near_forest_min),
        "near_forest_max": _stable_float_token(near_forest_max),
        "roof_color": (roof_color or "").strip().lower(),
        "roof_colors": normalized_colors,
        "city": city.strip().lower(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _report_status_from_change_type(change_type: str | None) -> str:
    mapping = {
        "unmodified": "unchanged",
        "modified": "modified",
        "removed": "removed",
        "added": "added",
    }
    return mapping.get(change_type or "", "modified")


def _extract_score(payload: dict[str, Any]) -> float:
    for feature in payload.get("features", []):
        props = feature.get("properties", {})
        if props.get("source") == "satellite_segmentation":
            try:
                return float(props.get("sam_score", 0.0))
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def _cache_segmentation_payload(dataset_key: str, gdf: Any, building_idx: int, payload: dict[str, Any]) -> None:
    """Persist one segmentation payload for report/building reuse."""
    if not dataset_key:
        return

    row = _get_building_row(gdf, building_idx)
    geom = _to_polygon(row.geometry)
    centroid = geom.centroid
    metrics = payload.get("metrics", {})

    upsert_building_analysis_cache(
        dataset_key=dataset_key,
        building_idx=int(building_idx),
        report_key=dataset_key,  # V0: report_key == dataset_key
        model_name=_SEGMENT_MODEL_NAME,
        algo_version=_SEGMENT_ALGO_VERSION,
        params_hash=_segment_params_hash(),
        lat=float(centroid.y),
        lon=float(centroid.x),
        shp_area_m2=float(metrics.get("shapefile_area_m2", 0.0)),
        sam_area_m2=float(metrics.get("segmented_area_m2", 0.0)),
        iou=float(metrics.get("iou", 0.0)),
        score=_extract_score(payload),
        status=_report_status_from_change_type(metrics.get("change_type")),
        feature_collection=payload,
        panel_png=None,
        error_text=None,
    )


def _xy(coord: Any) -> tuple[float, float]:
    """
    Return 2D (x, y) from a coordinate sequence.

    Handles 2D and 3D coordinate tuples by dropping extra dimensions.
    """
    if coord is None:
        raise ValueError("Coordinate is None")
    if len(coord) < 2:
        raise ValueError(f"Coordinate must have at least 2 values: {coord}")
    return float(coord[0]), float(coord[1])


def _assert_loaded() -> Any:
    gdf = _state.get("gdf")
    if gdf is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No shapefile loaded. Upload a zip file first.",
        )
    return gdf


def _gdf_from_cached_dataframe(dataframe_json: str) -> gpd.GeoDataFrame:
    payload = json.loads(dataframe_json)
    features = payload.get("features", [])
    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")

    ids: list[int] = []
    use_ids = len(features) == len(gdf)
    if use_ids:
        for feat in features:
            fid = feat.get("id")
            try:
                ids.append(int(fid))
            except (TypeError, ValueError):
                use_ids = False
                break
    if use_ids:
        gdf.index = ids
    return gdf


def _activate_dataset_key(dataset_key: str) -> Any:
    row = get_dataset_cache(dataset_key)
    if row is None:
        pending = _state.get("pending_dataset_keys") or set()
        if dataset_key in pending:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Dataset still processing: {dataset_key}",
            )
        failed = _state.get("failed_dataset_errors") or {}
        if dataset_key in failed:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Dataset processing failed: {failed[dataset_key]}",
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset not found: {dataset_key}",
        )

    try:
        gdf = _gdf_from_cached_dataframe(str(row["dataframe"]))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load cached dataset: {exc}",
        ) from exc

    _state["dataset_key"] = dataset_key
    _state["gdf"] = gdf
    state_values = row.get("state_values") or {}
    _state["shapefile_name"] = state_values.get("shapefile_name") or f"{dataset_key}.shp"
    return gdf


def _resolve_dataset(
    dataset_key: str | None = None,
    hash_key: str | None = None,
) -> Any:
    requested_key = dataset_key or hash_key
    if requested_key:
        active_key = _state.get("dataset_key")
        if _state.get("gdf") is None or active_key != requested_key:
            return _activate_dataset_key(str(requested_key))
        return _assert_loaded()
    return _assert_loaded()


def _build_buildings_payload(gdf: Any) -> dict[str, Any]:
    buildings = []
    for idx, row in gdf.iterrows():
        centroid = row.geometry.centroid
        buildings.append(
            {
                "index": int(idx),
                "latitude": float(centroid.y),
                "longitude": float(centroid.x),
            }
        )

    payload: dict[str, Any] = {"buildings": buildings, "total": len(buildings)}
    active_key = _state.get("dataset_key")
    if active_key:
        row = get_dataset_cache(str(active_key))
        if row:
            lat = float(row["lat"])
            lon = float(row["lon"])
            payload["lat"] = lat
            payload["lng"] = lon
            payload["lon"] = lon
            payload["center"] = {"lat": lat, "lng": lon}
            payload["dataset_key"] = str(active_key)
    return payload


def _get_building_row(gdf: Any, building_idx: int) -> Any:
    if building_idx not in gdf.index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Building index {building_idx} not found in shapefile.",
        )
    return gdf.loc[building_idx]


def _to_polygon(geom: Any) -> Polygon:
    if geom is None or geom.is_empty:
        raise ValueError("Geometry is empty")

    if isinstance(geom, Polygon):
        poly = geom
    elif isinstance(geom, MultiPolygon):
        poly = max(geom.geoms, key=lambda g: g.area)
    else:
        raise ValueError(f"Unsupported geometry type: {geom.geom_type}")

    if not poly.is_valid:
        poly = poly.buffer(0)

    if poly.is_empty:
        raise ValueError("Geometry became empty after validation")

    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)

    return poly


def _polygon_geojson_ring(poly: Polygon) -> list[list[float]]:
    coords = list(poly.exterior.coords)
    if not coords:
        raise ValueError("Polygon has no exterior coordinates")

    first_xy = _xy(coords[0])
    last_xy = _xy(coords[-1])
    if first_xy != last_xy:
        coords.append(coords[0])

    return [[_xy(c)[0], _xy(c)[1]] for c in coords]


def _nearest_building_index(gdf: Any, latitude: float, longitude: float) -> int:
    """
    Resolve nearest building index using a projected CRS to avoid centroid warnings
    and degree-space distance distortions.
    """
    gdf_metric = gdf.to_crs(epsg=3857)
    centroids_metric = gdf_metric.geometry.centroid
    query_metric = (
        gpd.GeoSeries([Point(float(longitude), float(latitude))], crs="EPSG:4326")
        .to_crs(epsg=3857)
        .iloc[0]
    )
    dists = centroids_metric.distance(query_metric)
    return int(dists.idxmin())


def _warm_models_on_startup() -> None:
    """Best-effort model warm-up so first request latency is reduced."""
    if _state["sam_model"] is None:
        try:
            logger.info("Startup warm-up: loading SAM model %s", _SAM_MODEL_ID)
            _state["sam_model"] = _load_sam(_SAM_MODEL_ID)
        except Exception as exc:
            logger.warning("Startup warm-up skipped for SAM: %s", exc)

    if (
        _state["open_geos_model"] is None
        or _state["open_geos_model_type"] != _OPEN_GEOS_MODEL_TYPE
    ):
        try:
            logger.info("Startup warm-up: loading OpenGeos model %s", _OPEN_GEOS_MODEL_TYPE)
            _state["open_geos_model"] = _load_open_geos(_OPEN_GEOS_MODEL_TYPE)
            _state["open_geos_model_type"] = _OPEN_GEOS_MODEL_TYPE
        except Exception as exc:
            logger.warning("Startup warm-up skipped for OpenGeos: %s", exc)


def _build_segment_geojson_from_idx(gdf: Any, building_idx: int) -> dict[str, Any]:
    row = _get_building_row(gdf, building_idx)

    shp_poly = _to_polygon(row.geometry)
    centroid = shp_poly.centroid
    lat, lon = float(centroid.y), float(centroid.x)

    logger.info(
        "Running segment-geospatial for building %s at (%.6f, %.6f)",
        building_idx,
        lat,
        lon,
    )

    image, bounds = fetch_satellite(lat, lon, zoom=19, size=640)
    image = suppress_shadows(image)
    width, height = image.size
    min_lon, min_lat, max_lon, max_lat = bounds

    def lonlat_to_px(lo: float, la: float) -> tuple[float, float]:
        return (
            (lo - min_lon) / (max_lon - min_lon) * width,
            (max_lat - la) / (max_lat - min_lat) * height,
        )

    def px_to_lonlat(col: float, row_px: float) -> tuple[float, float]:
        return (
            min_lon + (col / width) * (max_lon - min_lon),
            max_lat - (row_px / height) * (max_lat - min_lat),
        )

    shp_px = [lonlat_to_px(c[0], c[1]) for c in shp_poly.exterior.coords]

    pos_geo  = _sample_interior_points(shp_poly, n=_BATCH_N_POS)
    pos_geo += _sample_boundary_interior_points_open_geos(shp_poly, n=_BATCH_N_EDGE_POS)
    neg_geo  = _sample_exterior_points_open_geos(shp_poly, n=_BATCH_N_NEG)

    pos_px = [lonlat_to_px(lo_val, la_val) for lo_val, la_val in pos_geo]
    neg_px = [lonlat_to_px(lo_val, la_val) for lo_val, la_val in neg_geo]

    if (
        _state["open_geos_model"] is None
        or _state["open_geos_model_type"] != _OPEN_GEOS_MODEL_TYPE
    ):
        logger.info("Loading segment-geospatial model: %s", _OPEN_GEOS_MODEL_TYPE)
        _state["open_geos_model"] = _load_open_geos(_OPEN_GEOS_MODEL_TYPE)
        _state["open_geos_model_type"] = _OPEN_GEOS_MODEL_TYPE

    predictor = _state["open_geos_model"]

    shp_poly_px = Polygon(shp_px).buffer(0) if len(shp_px) >= 3 else None
    shp_bounds = shp_poly.bounds
    bx1, by1 = lonlat_to_px(shp_bounds[0], shp_bounds[3])
    bx2, by2 = lonlat_to_px(shp_bounds[2], shp_bounds[1])
    pad = _BATCH_BOX_PAD * max(abs(bx2 - bx1), abs(by2 - by1))
    prompt_box = (
        max(0.0, min(bx1, bx2) - pad),
        max(0.0, min(by1, by2) - pad),
        min(float(width - 1), max(bx1, bx2) + pad),
        min(float(height - 1), max(by1, by2) + pad),
    )

    mask, scores = run_open_geos(
        image,
        pos_px,
        neg_px,
        predictor=predictor,
        reference_polygon_px=shp_poly_px,
        box_px=prompt_box,
        multimask_output=True,
    )

    segmentation_score = float(np.max(scores)) if scores.size else 0.0

    seg_poly_px = _mask_to_polygon(mask) if mask is not None else None
    if seg_poly_px is None:
        logger.warning(
            "segment-geospatial returned empty mask for %s; using bbox fallback",
            building_idx,
        )
        bx1_f, by1_f = lonlat_to_px(shp_bounds[0], shp_bounds[3])
        bx2_f, by2_f = lonlat_to_px(shp_bounds[2], shp_bounds[1])
        seg_poly_px = Polygon(
            [(bx1_f, by1_f), (bx2_f, by1_f), (bx2_f, by2_f), (bx1_f, by2_f)]
        )

    seg_px_coords = list(seg_poly_px.exterior.coords)
    seg_geo_coords = [px_to_lonlat(*_xy(c)) for c in seg_px_coords]
    if seg_geo_coords and seg_geo_coords[0] != seg_geo_coords[-1]:
        seg_geo_coords.append(seg_geo_coords[0])

    seg_geo_poly = _to_polygon(Polygon(seg_geo_coords))

    union_area = shp_poly.union(seg_geo_poly).area
    iou = float(shp_poly.intersection(seg_geo_poly).area / union_area) if union_area > 0 else 0.0

    if iou >= _UNCHANGED_THRESHOLD:
        change_type = "unmodified"
    elif iou >= _MODIFIED_THRESHOLD:
        change_type = "modified"
    else:
        change_type = "removed"

    shapefile_area_m2 = float(_area_m2(shp_poly, lat, min_lon, min_lat))
    segmented_area_m2 = float(_area_m2(seg_geo_poly, lat, min_lon, min_lat))

    idx_int = int(building_idx)

    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "source": "shapefile",
                    "building_idx": idx_int,
                    "area_m2": shapefile_area_m2,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [_polygon_geojson_ring(shp_poly)],
                },
            },
            {
                "type": "Feature",
                "properties": {
                    "source": "satellite_segmentation",
                    "building_idx": idx_int,
                    "area_m2": segmented_area_m2,
                    "sam_score": segmentation_score,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [_polygon_geojson_ring(seg_geo_poly)],
                },
            },
        ],
        "metrics": {
            "iou": iou,
            "change_type": change_type,
            "shapefile_area_m2": shapefile_area_m2,
            "segmented_area_m2": segmented_area_m2,
        },
    }


def _build_debug_png_from_idx(gdf: Any, building_idx: int) -> tuple[bytes, dict[str, str]]:
    """
    Build legacy SAM debug visualization PNG for one building.

    This preserves the old /segment/byId and /segment/byCoords behavior
    under /debug/segment/*.
    """
    row = _get_building_row(gdf, building_idx)
    shp_poly = _to_polygon(row.geometry)
    centroid = shp_poly.centroid
    lat, lon = float(centroid.y), float(centroid.x)

    image, bounds = fetch_satellite(lat, lon, zoom=19, size=640)
    width, height = image.size
    min_lon, min_lat, max_lon, max_lat = bounds

    def lonlat_to_px(lo: float, la: float) -> tuple[float, float]:
        return (
            (lo - min_lon) / (max_lon - min_lon) * width,
            (max_lat - la) / (max_lat - min_lat) * height,
        )

    def px_to_lonlat(col: float, row_px: float) -> tuple[float, float]:
        return (
            min_lon + (col / width) * (max_lon - min_lon),
            max_lat - (row_px / height) * (max_lat - min_lat),
        )

    shp_px = [lonlat_to_px(c[0], c[1]) for c in shp_poly.exterior.coords]

    # Keep legacy SAM prompt counts unchanged.
    pos_geo = _sample_interior_points(shp_poly, n=12)
    neg_geo = _sample_exterior_points(shp_poly, n=8)
    pos_px = [lonlat_to_px(lo_val, la_val) for lo_val, la_val in pos_geo]
    neg_px = [lonlat_to_px(lo_val, la_val) for lo_val, la_val in neg_geo]

    if _state["sam_model"] is None:
        logger.info("Loading SAM model: %s", _SAM_MODEL_ID)
        _state["sam_model"] = _load_sam(_SAM_MODEL_ID)

    sam_obj, sam_proc, device = _state["sam_model"]
    mask, scores = run_sam(
        image,
        pos_px,
        neg_px,
        model=sam_obj,
        processor=sam_proc,
        device=device,
    )
    best_score = float(np.max(scores)) if scores.size else 0.0

    shp_bounds = shp_poly.bounds

    seg_poly_px = _mask_to_polygon(mask) if mask is not None else None
    if seg_poly_px is None:
        logger.warning("SAM returned empty mask for %s; using shapefile bbox as fallback", building_idx)
        bx1_f, by1_f = lonlat_to_px(shp_bounds[0], shp_bounds[3])
        bx2_f, by2_f = lonlat_to_px(shp_bounds[2], shp_bounds[1])
        seg_poly_px = Polygon(
            [(bx1_f, by1_f), (bx2_f, by1_f), (bx2_f, by2_f), (bx1_f, by2_f)]
        )
    seg_px = list(seg_poly_px.exterior.coords)

    seg_geo_coords = [px_to_lonlat(*_xy(c)) for c in seg_px]
    if seg_geo_coords and seg_geo_coords[0] != seg_geo_coords[-1]:
        seg_geo_coords.append(seg_geo_coords[0])
    seg_geo_poly = _to_polygon(Polygon(seg_geo_coords))

    shp_area = float(_area_m2(shp_poly, lat, min_lon, min_lat))
    seg_area = float(_area_m2(seg_geo_poly, lat, min_lon, min_lat))

    union_area = shp_poly.union(seg_geo_poly).area
    iou = float(shp_poly.intersection(seg_geo_poly).area / union_area) if union_area > 0 else 0.0

    all_pts = shp_px + [(_xy(c)[0], _xy(c)[1]) for c in seg_px] + pos_px + neg_px
    pad_px = 90
    scale = 3
    cx1 = max(0, min(p[0] for p in all_pts) - pad_px)
    cy1 = max(0, min(p[1] for p in all_pts) - pad_px)
    cx2 = min(width, max(p[0] for p in all_pts) + pad_px)
    cy2 = min(height, max(p[1] for p in all_pts) + pad_px)
    crop_w, crop_h = int(cx2 - cx1), int(cy2 - cy1)
    scaled_w, scaled_h = crop_w * scale, crop_h * scale

    sat_big = (
        image.convert("RGB")
        .crop((int(cx1), int(cy1), int(cx2), int(cy2)))
        .resize((scaled_w, scaled_h), Image.LANCZOS)
    )

    def cs(pts: list[tuple[float, float]] | list[Any]) -> list[tuple[float, float]]:
        return [((_xy(c)[0] - cx1) * scale, (_xy(c)[1] - cy1) * scale) for c in pts]

    shp_scaled = cs(shp_px)
    seg_scaled = cs(seg_px)
    pos_scaled = cs(pos_px)
    neg_scaled = cs(neg_px)

    shp_poly_scaled = Polygon(shp_scaled).buffer(0) if len(shp_scaled) >= 3 else None
    seg_poly_scaled = Polygon(seg_scaled).buffer(0) if len(seg_scaled) >= 3 else None

    p1 = _panel_shapefile(scaled_w, scaled_h, shp_scaled, shp_area, len(shp_px) - 1)
    p2 = _panel_satellite(sat_big)
    p3 = _panel_sam(sat_big, seg_scaled, pos_scaled, neg_scaled, seg_area, best_score)
    p4 = _panel_change(sat_big, shp_poly_scaled, seg_poly_scaled, iou, seg_area, shp_area)

    panel_h = scaled_h + BAR
    canvas = Image.new("RGB", (scaled_w * 2 + 4, panel_h * 2 + 4), (25, 25, 25))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (scaled_w + 4, 0))
    canvas.paste(p3, (0, panel_h + 4))
    canvas.paste(p4, (scaled_w + 4, panel_h + 4))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    buf.seek(0)

    headers = {
        "X-Building-Index": str(int(building_idx)),
        "X-Latitude": str(lat),
        "X-Longitude": str(lon),
        "X-IoU": f"{iou:.4f}",
        "X-SAM-Score": f"{best_score:.4f}",
        "X-Shapefile-Area-m2": f"{shp_area:.1f}",
        "X-SAM-Area-m2": f"{seg_area:.1f}",
    }
    return buf.read(), headers


@geo_mirror_router.post("/upload-zip")
async def upload_zip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Upload a zip file for processing."""
    if not file.filename or not file.filename.endswith(".zip"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be a .zip file",
        )

    temp_dir = tempfile.mkdtemp()
    temp_zip_path = Path(temp_dir) / file.filename

    try:
        with open(temp_zip_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        dataset_key = _sha256_file(temp_zip_path)
        existing = get_dataset_cache(dataset_key)
        if existing is not None:
            return {
                "message": "Duplicate dataset already exists.",
                "filename": file.filename,
                "dataset_key": dataset_key,
                "hashKey": dataset_key,
                "status": "ready",
                "created_new": False,
                "duplicate": True,
            }

        if dataset_key in (_state.get("pending_dataset_keys") or set()):
            return {
                "message": "Duplicate dataset upload is already processing.",
                "filename": file.filename,
                "dataset_key": dataset_key,
                "hashKey": dataset_key,
                "status": "processing",
                "created_new": False,
                "duplicate": True,
            }

        _state["pending_dataset_keys"].add(dataset_key)
        (_state.get("failed_dataset_errors") or {}).pop(dataset_key, None)
        background_tasks.add_task(process_zip_file, str(temp_zip_path), dataset_key)

        return {
            "message": "File uploaded successfully",
            "filename": file.filename,
            "dataset_key": dataset_key,
            "hashKey": dataset_key,  # frontend compatibility alias
            "status": "processing",
            "created_new": True,
            "duplicate": False,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to upload file: {str(exc)}",
        ) from exc
    finally:
        await file.close()


@geo_mirror_router.get("/datasets")
async def list_datasets(limit: int = 100):
    """List cached datasets for side-panel history."""
    rows = list_datasets_cache(limit=limit)
    datasets: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            lat = float(item["lat"])
            lon = float(item["lon"])
            item["lng"] = lon
            item["center"] = {"lat": lat, "lng": lon}
        except Exception:
            pass
        datasets.append(item)
    return {
        "datasets": datasets,
        "total": len(datasets),
    }


@geo_mirror_router.delete("/datasets/{dataset_key}")
async def delete_dataset(dataset_key: str):
    """Delete one dataset and all associated cached artifacts."""
    deleted = delete_dataset_cache(dataset_key)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset not found: {dataset_key}",
        )

    _state["pending_dataset_keys"].discard(dataset_key)
    (_state.get("failed_dataset_errors") or {}).pop(dataset_key, None)

    filter_mem_cache: dict[tuple[str, str], dict[str, Any]] = _state.get("filter_result_cache") or {}
    for key in list(filter_mem_cache.keys()):
        if key and key[0] == dataset_key:
            filter_mem_cache.pop(key, None)

    proximity_cache = _state.get("proximity_cache") or {}
    for cache_name in ("road", "nature", "roof"):
        cache_bucket = proximity_cache.get(cache_name) or {}
        for key in list(cache_bucket.keys()):
            if isinstance(key, tuple) and key and key[0] == dataset_key:
                cache_bucket.pop(key, None)

    if _state.get("dataset_key") == dataset_key:
        _state["dataset_key"] = None
        _state["gdf"] = None
        _state["shapefile_name"] = None

    shutil.rmtree(Path("cache") / "osm" / dataset_key, ignore_errors=True)
    shutil.rmtree(Path("cache") / "tile_cache" / dataset_key, ignore_errors=True)

    return {
        "status": "ok",
        "dataset_key": dataset_key,
        "deleted": True,
    }


@geo_mirror_router.post("/load-by-hash")
async def load_by_hash(payload: dict[str, Any] = Body(...)):
    """
    Compatibility endpoint to activate dataset by hash key.
    Accepts either `hashKey` or `dataset_key`.
    """
    key = payload.get("dataset_key") or payload.get("hashKey")
    if not key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="dataset_key (or hashKey) is required.",
        )

    gdf = _activate_dataset_key(str(key))
    result = _build_buildings_payload(gdf)
    result["status"] = "ready"
    return result


@geo_mirror_router.get("/buildings")
async def list_buildings(dataset_key: str | None = None, hashKey: str | None = None):
    """List all buildings from the loaded shapefile."""
    gdf = _resolve_dataset(dataset_key=dataset_key, hash_key=hashKey)
    return _build_buildings_payload(gdf)


@geo_mirror_router.get("/image")
async def get_image(building_idx: int, dataset_key: str | None = None, hashKey: str | None = None):
    """Retrieve a satellite image for a building from the loaded shapefile."""
    gdf = _resolve_dataset(dataset_key=dataset_key, hash_key=hashKey)
    row = _get_building_row(gdf, building_idx)

    centroid = row.geometry.centroid
    lat, lon = float(centroid.y), float(centroid.x)

    try:
        image, bounds = fetch_satellite(lat, lon)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)

        return Response(
            content=buf.read(),
            media_type="image/png",
            headers={
                "X-Latitude": str(lat),
                "X-Longitude": str(lon),
                "X-Bounds": ",".join(str(b) for b in bounds),
            },
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch satellite image: {str(exc)}",
        ) from exc


@geo_mirror_router.get("/segment/byId")
async def segment_by_id(
    building_idx: int,
    dataset_key: str | None = None,
    hashKey: str | None = None,
):
    """Run segment-geospatial for one building and return GeoJSON."""
    gdf = _resolve_dataset(dataset_key=dataset_key, hash_key=hashKey)
    cache_dataset_key = str(_state.get("dataset_key") or "default")

    cached = get_building_analysis_cache(
        dataset_key=cache_dataset_key,
        building_idx=int(building_idx),
        model_name=_SEGMENT_MODEL_NAME,
        algo_version=_SEGMENT_ALGO_VERSION,
        params_hash=_segment_params_hash(),
    )
    if cached and cached.get("feature_collection"):
        return JSONResponse(
            content=cached["feature_collection"],
            media_type="application/geo+json",
            headers={"X-Cache": "HIT"},
        )

    try:
        payload = _build_segment_geojson_from_idx(gdf, building_idx)
        _cache_segmentation_payload(cache_dataset_key, gdf, building_idx, payload)
        return JSONResponse(
            content=payload,
            media_type="application/geo+json",
            headers={"X-Cache": "MISS"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Segmentation failed for building %s: %s", building_idx, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Segmentation failed: {str(exc)}",
        ) from exc


@geo_mirror_router.get("/segment/byCoords")
async def segment_by_coords(
    latitude: float,
    longitude: float,
    dataset_key: str | None = None,
    hashKey: str | None = None,
):
    """Find nearest building to input coords and return GeoJSON segmentation."""
    gdf = _resolve_dataset(dataset_key=dataset_key, hash_key=hashKey)
    cache_dataset_key = str(_state.get("dataset_key") or "default")

    building_idx = _nearest_building_index(gdf, latitude, longitude)

    logger.info(
        "Nearest building to (%.6f, %.6f): index=%s",
        latitude,
        longitude,
        building_idx,
    )

    cached = get_building_analysis_cache(
        dataset_key=cache_dataset_key,
        building_idx=int(building_idx),
        model_name=_SEGMENT_MODEL_NAME,
        algo_version=_SEGMENT_ALGO_VERSION,
        params_hash=_segment_params_hash(),
    )
    if cached and cached.get("feature_collection"):
        return JSONResponse(
            content=cached["feature_collection"],
            media_type="application/geo+json",
            headers={"X-Cache": "HIT"},
        )

    try:
        payload = _build_segment_geojson_from_idx(gdf, building_idx)
        _cache_segmentation_payload(cache_dataset_key, gdf, building_idx, payload)
        return JSONResponse(
            content=payload,
            media_type="application/geo+json",
            headers={"X-Cache": "MISS"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Segmentation by coords failed for (%.6f, %.6f): %s",
            latitude,
            longitude,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Segmentation failed: {str(exc)}",
        ) from exc

@geo_mirror_router.get("/debug/segment/byId")
async def debug_segment_by_id(building_idx: int):
    """Legacy debug endpoint: returns PNG visualization for a building index."""
    gdf = _assert_loaded()
    try:
        content, headers = _build_debug_png_from_idx(gdf, building_idx)
        return Response(content=content, media_type="image/png", headers=headers)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Debug segmentation failed for building %s: %s", building_idx, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Debug segmentation failed: {str(exc)}",
        ) from exc


@geo_mirror_router.get("/debug/segment/byCoords")
async def debug_segment_by_coords(latitude: float, longitude: float):
    """Legacy debug endpoint: returns PNG visualization for nearest building."""
    gdf = _assert_loaded()
    building_idx = _nearest_building_index(gdf, latitude, longitude)

    try:
        content, headers = _build_debug_png_from_idx(gdf, building_idx)
        return Response(content=content, media_type="image/png", headers=headers)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Debug segmentation by coords failed for (%.6f, %.6f): %s",
            latitude,
            longitude,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Debug segmentation failed: {str(exc)}",
        ) from exc

@geo_mirror_router.get("/filter-buildings")
async def filter_buildings(
    dataset_key: str | None = None,
    hashKey: str | None = None,

    area_min_m2: float = 0,
    area_max_m2: float = float("inf"),

    near_road_min: float = float(0),
    near_road_max: float = float("inf"),

    near_water_min: float = float(0),
    near_water_max: float = float("inf"),

    near_forest_min: float = float(0),
    near_forest_max: float = float("inf"),

    roof_color: str | None = None,
    roof_colors: str | None = None,

    city: str = "onahama",
):
    """
    Filter buildings using radius-based filters (AND logic).
    Contract-compliant input/output.
    """

    # Lazy imports avoid import-time hardcoded shapefile assumptions.
    from features.nature_detector import check_buildings_near_nature as check_nature
    from features.road_detector import check_buildings_near_roads
    from features.roof_color_v2 import (
        VALID_COLORS,
        find__all_roof_colors_async,
        find_one_roof_colors_async,
    )
    valid_filter_colors = set(VALID_COLORS) | {"unknown"}

    # 1) Resolve dataset context.
    gdf = _resolve_dataset(dataset_key=dataset_key, hash_key=hashKey)
    active_dataset_key = str(_state.get("dataset_key") or "default")
    osm_cache_dir = Path("cache") / "osm" / active_dataset_key
    tile_cache_dir = Path("cache") / "tile_cache" / active_dataset_key

    # 2) Validate numeric filter bounds.
    def validate(min_v, max_v, name):
        if min_v < 0 or max_v < 0:
            raise HTTPException(400, f"{name} cannot be negative")
        if min_v > max_v:
            raise HTTPException(400, f"{name}_min > {name}_max")

    validate(area_min_m2, area_max_m2, "area")
    validate(near_road_min, near_road_max, "near_road")
    validate(near_water_min, near_water_max, "near_water")
    validate(near_forest_min, near_forest_max, "near_forest")

    requested_roof_colors: list[str] = []
    if roof_colors:
        requested_roof_colors.extend(
            [x.strip().lower() for x in roof_colors.split(",") if x and x.strip()]
        )
    if roof_color and roof_color.strip():
        requested_roof_colors.append(roof_color.strip().lower())
    # Deduplicate while preserving user order.
    requested_roof_colors = list(dict.fromkeys(requested_roof_colors))

    filter_key = _filter_cache_key(
        area_min_m2=area_min_m2,
        area_max_m2=area_max_m2,
        near_road_min=near_road_min,
        near_road_max=near_road_max,
        near_water_min=near_water_min,
        near_water_max=near_water_max,
        near_forest_min=near_forest_min,
        near_forest_max=near_forest_max,
        roof_color=roof_color,
        roof_colors=requested_roof_colors,
        city=city,
    )
    mem_key = (active_dataset_key, filter_key)

    filter_mem_cache: dict[tuple[str, str], dict[str, Any]] = _state.setdefault("filter_result_cache", {})
    cached_response = filter_mem_cache.get(mem_key)
    if cached_response is not None:
        return JSONResponse(content=cached_response, headers={"X-Cache": "HIT", "X-Filter-Cache": "MEMORY"})

    cached_db_response = get_filter_result_cache(active_dataset_key, filter_key)
    if cached_db_response is not None:
        filter_mem_cache[mem_key] = cached_db_response
        return JSONResponse(content=cached_db_response, headers={"X-Cache": "HIT", "X-Filter-Cache": "DB"})

    # 3) Precompute candidate sets per filter.
    valid_sets = []
    proximity_cache = _state.setdefault("proximity_cache", {})
    road_cache: dict[tuple[Any, ...], set[Any]] = proximity_cache.setdefault("road", {})
    nature_cache: dict[tuple[Any, ...], set[Any]] = proximity_cache.setdefault("nature", {})
    roof_cache: dict[tuple[Any, ...], set[Any]] = proximity_cache.setdefault("roof", {})

    def _road_hits(radius_m: float) -> set[Any]:
        key = (
            active_dataset_key,
            city.strip().lower(),
            _stable_float_token(radius_m),
            "all",
        )
        if key in road_cache:
            return road_cache[key]
        result = check_buildings_near_roads(
            radius_m=radius_m,
            road_types=["all"],
            city=city,
            out_path=None,
            gdf=gdf,
            osm_cache_dir=osm_cache_dir,
        )
        hits = set(result.keys())
        road_cache[key] = hits
        return hits

    def _nature_hits(radius_m: float, nature_types: list[str]) -> set[Any]:
        key = (
            active_dataset_key,
            city.strip().lower(),
            _stable_float_token(radius_m),
            tuple(sorted(nature_types)),
        )
        if key in nature_cache:
            return nature_cache[key]
        result = check_nature(
            radius_m=radius_m,
            nature_types=nature_types,
            city=city,
            out_path=None,
            gdf=gdf,
            osm_cache_dir=osm_cache_dir,
        )
        hits = set(result.keys())
        nature_cache[key] = hits
        return hits

    def _roof_result_to_index_hits(raw: Any) -> set[int]:
        """
        Normalize roof-color matcher output keys into gdf index values.
        The async detector returns building IDs as strings, not guaranteed to be gdf indices.
        """
        if isinstance(raw, dict):
            raw_keys = list(raw.keys())
        elif isinstance(raw, (set, list, tuple)):
            raw_keys = list(raw)
        else:
            raw_keys = []

        building_id_to_index: dict[str, int] = {}
        if "建物ID" in gdf.columns:
            for idx_local, bid in gdf["建物ID"].items():
                s = str(bid).strip()
                if s:
                    building_id_to_index[s] = int(idx_local)
                    # Common normalization for numeric IDs stored as float strings.
                    if s.endswith(".0"):
                        building_id_to_index[s[:-2]] = int(idx_local)

        hits: set[int] = set()
        for key_val in raw_keys:
            s = str(key_val).strip()
            if not s:
                continue
            if s in building_id_to_index:
                hits.add(int(building_id_to_index[s]))
                continue
            try:
                idx_val = int(float(s))
            except (TypeError, ValueError):
                continue
            if idx_val in gdf.index:
                hits.add(int(idx_val))
        return hits

    def _roof_result_to_index_color_map(raw: Any) -> dict[int, str]:
        """
        Normalize all-roof-color output into {building_idx: roof_color}.
        """
        if not isinstance(raw, dict):
            return {}
        building_id_to_index: dict[str, int] = {}
        if "建物ID" in gdf.columns:
            for idx_local, bid in gdf["建物ID"].items():
                s = str(bid).strip()
                if s:
                    building_id_to_index[s] = int(idx_local)
                    if s.endswith(".0"):
                        building_id_to_index[s[:-2]] = int(idx_local)

        labels: dict[int, str] = {}
        for key_val, color_val in raw.items():
            color_name = str(color_val).strip().lower()
            if color_name not in VALID_COLORS:
                color_name = "unknown"
            s = str(key_val).strip()
            if not s:
                continue
            idx_hit: int | None = None
            if s in building_id_to_index:
                idx_hit = int(building_id_to_index[s])
            else:
                try:
                    idx_guess = int(float(s))
                except (TypeError, ValueError):
                    idx_guess = None
                if idx_guess is not None and idx_guess in gdf.index:
                    idx_hit = int(idx_guess)
            if idx_hit is not None:
                labels[idx_hit] = color_name
        return labels

    def _expanded_roof_colors(requested: str) -> list[str]:
        """
        Lenient color expansion for filtering only.
        Stored labels remain unchanged.
        """
        c = requested.strip().lower()
        groups = {
            # Keep primary colors lenient.
            "red": ["red", "orange", "pink", "brown"],
            "blue": ["blue", "purple", "grey"],
            "green": ["green", "yellow"],
            "yellow": ["yellow", "orange", "brown"],
            # Keep neutrals exact so DB counts map cleanly in UI.
            "white": ["white"],
            "black": ["black"],
            "orange": ["orange", "yellow", "red", "brown"],
            "purple": ["purple", "blue", "pink"],
            "pink": ["pink", "red", "purple"],
            "brown": ["brown", "orange", "yellow", "black"],
            "grey": ["grey"],
            "unknown": ["unknown"],
        }
        expanded = groups.get(c, [c])
        # Keep only detector-supported colors, preserving order.
        seen: set[str] = set()
        cleaned: list[str] = []
        for color_name in expanded:
            if color_name in valid_filter_colors and color_name not in seen:
                seen.add(color_name)
                cleaned.append(color_name)
        return cleaned or [c]

    async def _ensure_roof_color_labels_cached() -> dict[int, str]:
        """
        Ensure we have per-building roof labels cached in DB for this dataset.
        """
        cached_count = count_roof_color_cache(active_dataset_key)
        if cached_count >= len(gdf):
            return get_roof_color_cache(active_dataset_key)

        logger.info(
            "Roof color cache miss/incomplete for dataset=%s (%d/%d). Building cache now.",
            active_dataset_key,
            cached_count,
            len(gdf),
        )
        all_raw = await find__all_roof_colors_async(
            zoom=19,
            hue_tolerance=32,
            out_path=None,
            gdf=gdf,
            tile_cache_dir=tile_cache_dir,
        )
        normalized = _roof_result_to_index_color_map(all_raw)
        if normalized:
            upsert_roof_color_cache(active_dataset_key, normalized)
        return get_roof_color_cache(active_dataset_key)

    # --- ROAD ---
    if near_road_max != float("inf"):
        road_max_hits = _road_hits(near_road_max)
        if near_road_min <= 0:
            buildings_in_range_road = road_max_hits
        else:
            buildings_in_range_road = road_max_hits - _road_hits(near_road_min)
        valid_sets.append(buildings_in_range_road)

    # --- WATER ---
    if near_water_max != float("inf"):
        water_max_hits = _nature_hits(near_water_max, ["water"])
        if near_water_min <= 0:
            buildings_in_range_water = water_max_hits
        else:
            buildings_in_range_water = water_max_hits - _nature_hits(near_water_min, ["water"])
        valid_sets.append(buildings_in_range_water)

    # --- FOREST/PARK/NATURE RESERVE ---
    # `park` includes leisure=park and leisure=nature_reserve in nature_detector.
    if near_forest_max != float("inf"):
        forest_types = ["forest", "park", "green"]
        forest_max_hits = _nature_hits(near_forest_max, forest_types)
        if near_forest_min <= 0:
            buildings_in_range_forest = forest_max_hits
        else:
            buildings_in_range_forest = forest_max_hits - _nature_hits(near_forest_min, forest_types)
        valid_sets.append(buildings_in_range_forest)

    # --- ROOF COLOR ---
    if requested_roof_colors:
        invalid = [c for c in requested_roof_colors if c not in valid_filter_colors]
        if invalid:
            raise HTTPException(
                400,
                f"Invalid roof colors: {invalid}. Allowed: {', '.join(sorted(valid_filter_colors))}",
            )

        candidate_set: set[str] = set()
        for requested in requested_roof_colors:
            candidate_set.update(_expanded_roof_colors(requested))

        labels_by_idx = await _ensure_roof_color_labels_cached()
        combined_roof_hits: set[int] = {
            int(idx)
            for idx, label in labels_by_idx.items()
            if str(label).strip().lower() in candidate_set
        }

        # Fallback path: if label cache is unexpectedly empty, keep old direct matcher path.
        if not combined_roof_hits and not labels_by_idx:
            for candidate in sorted(candidate_set):
                if candidate == "unknown":
                    # "unknown" cannot be directly inferred via detector API; only via cached labels.
                    continue
                roof_key = (active_dataset_key, candidate)
                if roof_key in roof_cache:
                    candidate_hits = roof_cache[roof_key]
                else:
                    roof_results_raw = await find_one_roof_colors_async(
                        color=candidate,
                        hue_tolerance=32,
                        out_path=None,
                        gdf=gdf,
                        tile_cache_dir=tile_cache_dir,
                    )
                    candidate_hits = _roof_result_to_index_hits(roof_results_raw)
                    roof_cache[roof_key] = candidate_hits
                combined_roof_hits |= set(candidate_hits)

        valid_sets.append(combined_roof_hits)

    # 4) Combine all active filters (AND logic).
    if valid_sets:
        valid_indices = set.intersection(*valid_sets)
    else:
        valid_indices = set(gdf.index)

    # 5) Apply area bounds and build response payload.
    results = {}

    for idx in valid_indices:
        if idx not in gdf.index:
            continue
        row = gdf.loc[idx]
        geom = row.geometry

        if geom is None or geom.is_empty:
            continue

        centroid = geom.centroid
        lat = centroid.y

        # ---- AREA ----
        area = _area_m2(geom, lat, centroid.x, centroid.y)

        if not (area_min_m2 <= area <= area_max_m2):
            continue

        # ---- GEOJSON OUTPUT ----
        results[str(idx)] = {
            "type": "Feature",
            "properties": {
                "building_idx": int(idx)
            },
            "geometry": geom.__geo_interface__,
        }

    response_payload = {
        "buildings": results,
        "total": len(results),
    }
    filter_mem_cache[mem_key] = response_payload
    upsert_filter_result_cache(active_dataset_key, filter_key, response_payload)
    return JSONResponse(content=response_payload, headers={"X-Cache": "MISS", "X-Filter-Cache": "COMPUTED"})


# Batch segmentation.


def _tile_key(lat: float, lon: float, zoom: int = 19) -> tuple[int, int, int]:
    """Web Mercator tile index. Buildings in the same ~61 m cell share a key."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y, zoom


def _tile_center(x: int, y: int, zoom: int) -> tuple[float, float]:
    n = 2 ** zoom
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 0.5) / n))))
    lon = (x + 0.5) / n * 360.0 - 180.0
    return lat, lon


def _report_row_from_cache_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "building_idx": int(item["building_idx"]),
        "lat": float(item["lat"]),
        "lon": float(item["lon"]),
        "shp_area_m2": float(item["shp_area_m2"]),
        "sam_area_m2": float(item["sam_area_m2"]),
        "iou": float(item["iou"]),
        "score": float(item["score"]),
        "status": str(item["status"]),
        "panel_img": None,
    }


@geo_mirror_router.post("/roof-colors/cache/rebuild")
async def rebuild_roof_color_cache(
    dataset_key: str | None = Body(default=None, embed=True),
    hashKey: str | None = Body(default=None, embed=True),
):
    """
    Build/refresh per-building roof-color labels in DB for one dataset.
    """
    from features.roof_color_v2 import VALID_COLORS, find__all_roof_colors_async

    gdf = _resolve_dataset(dataset_key=dataset_key, hash_key=hashKey)
    active_dataset_key = str(_state.get("dataset_key") or "default")
    tile_cache_dir = Path("cache") / "tile_cache" / active_dataset_key

    building_id_to_index: dict[str, int] = {}
    if "建物ID" in gdf.columns:
        for idx_local, bid in gdf["建物ID"].items():
            s = str(bid).strip()
            if s:
                building_id_to_index[s] = int(idx_local)
                if s.endswith(".0"):
                    building_id_to_index[s[:-2]] = int(idx_local)

    def _normalize(raw: dict[str, str]) -> dict[int, str]:
        labels: dict[int, str] = {}
        for key_val, color_val in raw.items():
            color_name = str(color_val).strip().lower()
            if color_name not in VALID_COLORS:
                color_name = "unknown"
            s = str(key_val).strip()
            if not s:
                continue
            idx_hit: int | None = None
            if s in building_id_to_index:
                idx_hit = int(building_id_to_index[s])
            else:
                try:
                    idx_guess = int(float(s))
                except (TypeError, ValueError):
                    idx_guess = None
                if idx_guess is not None and idx_guess in gdf.index:
                    idx_hit = int(idx_guess)
            if idx_hit is not None:
                labels[idx_hit] = color_name
        return labels

    all_raw = await find__all_roof_colors_async(
        zoom=19,
        hue_tolerance=32,
        out_path=None,
        gdf=gdf,
        tile_cache_dir=tile_cache_dir,
    )
    labels_by_idx = _normalize(all_raw if isinstance(all_raw, dict) else {})
    if labels_by_idx:
        upsert_roof_color_cache(active_dataset_key, labels_by_idx)

    cached = get_roof_color_cache(active_dataset_key)
    counts: dict[str, int] = {}
    for label in cached.values():
        key = str(label).strip().lower()
        counts[key] = counts.get(key, 0) + 1

    return {
        "status": "ok",
        "dataset_key": active_dataset_key,
        "total_buildings": int(len(gdf)),
        "cached_labels": int(len(cached)),
        "counts": counts,
    }


@geo_mirror_router.post("/report/generate")
async def generate_report(
    dataset_key: str | None = Body(default=None, embed=True),
    hashKey: str | None = Body(default=None, embed=True),
    building_indices: list[int] | None = Body(default=None, embed=True),
    max_buildings: int | None = Body(default=None, embed=True),
    use_cached_pdf: bool = Body(default=True, embed=True),
):
    """
    Build (or reuse) report PDF for the active dataset.

    Report cache identity is request-scoped for each dataset.
    """
    active_dataset_key = str(_state.get("dataset_key") or "")
    target_dataset_key = str(dataset_key or hashKey or active_dataset_key)
    if not target_dataset_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="dataset_key (or hashKey) is required.",
        )

    gdf = _resolve_dataset(dataset_key=target_dataset_key)

    indices = list(building_indices) if building_indices is not None else list(gdf.index)
    indices = [int(i) for i in indices if i in gdf.index]
    if max_buildings is not None and max_buildings > 0:
        indices = indices[:max_buildings]
    if not indices:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid building indices.",
        )

    params_hash = _segment_params_hash()
    report_key = _report_cache_key(
        dataset_key=target_dataset_key,
        building_indices=indices,
        max_buildings=max_buildings,
        params_hash=params_hash,
    )
    process_name = str(_state.get("shapefile_name") or "")
    if not process_name:
        row = get_dataset_cache(target_dataset_key)
        state_vals = (row or {}).get("state_values") if row else {}
        process_name = str((state_vals or {}).get("shapefile_name") or "")
    report_filename = _report_download_filename(process_name, target_dataset_key)

    if use_cached_pdf:
        cached_pdf = get_report_artifact_cache(report_key, "pdf")
        if cached_pdf is not None:
            return Response(
                content=cached_pdf["artifact_blob"],
                media_type=cached_pdf["mime_type"],
                headers={
                    "X-Report-Cache": "HIT",
                    "X-Report-Key": report_key,
                    "X-Report-Filename": report_filename,
                    "Content-Disposition": f'attachment; filename="{report_filename}"',
                },
            )

    report_rows: list[dict[str, Any]] = []
    for idx in indices:
        cached = get_building_analysis_cache(
            dataset_key=target_dataset_key,
            building_idx=int(idx),
            model_name=_SEGMENT_MODEL_NAME,
            algo_version=_SEGMENT_ALGO_VERSION,
            params_hash=params_hash,
        )
        if cached is None or not cached.get("feature_collection"):
            payload = _build_segment_geojson_from_idx(gdf, int(idx))
            _cache_segmentation_payload(target_dataset_key, gdf, int(idx), payload)
            cached = get_building_analysis_cache(
                dataset_key=target_dataset_key,
                building_idx=int(idx),
                model_name=_SEGMENT_MODEL_NAME,
                algo_version=_SEGMENT_ALGO_VERSION,
                params_hash=params_hash,
            )

        if cached is not None:
            report_rows.append(_report_row_from_cache_item(cached))

    if not report_rows:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No report rows could be generated.",
        )

    try:
        from satellite.report import generate_report_pdf
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Report module unavailable: {exc}",
        ) from exc

    generated_at = datetime.utcnow()
    report_id = f"GEO-{report_key[:8].upper()}"
    pdf_bytes = generate_report_pdf(
        gdf=gdf,
        results=report_rows,
        shapefile_name=str(_state.get("shapefile_name") or "unknown.shp"),
        generated_at=generated_at,
        metadata={"report_id": report_id},
    )

    counts = {"unchanged": 0, "modified": 0, "removed": 0, "added": 0}
    for row in report_rows:
        status_name = row["status"]
        if status_name in counts:
            counts[status_name] += 1

    ious = [float(r["iou"]) for r in report_rows if r["status"] != "added"]
    mean_iou = float(np.mean(ious)) if ious else 0.0
    min_lon, min_lat, max_lon, max_lat = gdf.total_bounds

    upsert_report_run_cache(
        report_key=report_key,
        dataset_key=target_dataset_key,
        config_hash=None,
        request_json={
            "building_indices": indices,
            "max_buildings": max_buildings,
            "use_cached_pdf": use_cached_pdf,
        },
        model_name=_SEGMENT_MODEL_NAME,
        algo_version=_SEGMENT_ALGO_VERSION,
        params_hash=params_hash,
        thresholds_json={
            "unchanged_threshold": _UNCHANGED_THRESHOLD,
            "modified_threshold": _MODIFIED_THRESHOLD,
        },
        total_buildings=int(len(gdf)),
        analysed_buildings=int(len(report_rows)),
        unchanged_count=int(counts["unchanged"]),
        modified_count=int(counts["modified"]),
        removed_count=int(counts["removed"]),
        added_count=int(counts["added"]),
        mean_iou=mean_iou,
        bounds_json={
            "min_lon": float(min_lon),
            "min_lat": float(min_lat),
            "max_lon": float(max_lon),
            "max_lat": float(max_lat),
        },
    )
    upsert_report_artifact_cache(
        report_key=report_key,
        artifact_type="pdf",
        mime_type="application/pdf",
        artifact_blob=pdf_bytes,
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "X-Report-Cache": "MISS",
            "X-Report-Key": report_key,
            "X-Report-Filename": report_filename,
            "Content-Disposition": f'attachment; filename="{report_filename}"',
        },
    )


def _batch_segment_one(
    gdf: Any,
    building_idx: int,
    predictor: Any,
    image: Image.Image,
    bounds: tuple[float, float, float, float],
    skip_set_image: bool,
) -> dict[str, Any]:
    """
    Segment one building against a pre-fetched tile image.
    Uses finetuned prompt counts and classification thresholds.
    skip_set_image=True when the caller already called predictor.set_image() for this tile.
    """
    row = _get_building_row(gdf, building_idx)
    shp_poly = _to_polygon(row.geometry)
    centroid  = shp_poly.centroid
    lat, lon  = float(centroid.y), float(centroid.x)

    width, height = image.size
    min_lon, min_lat, max_lon, max_lat = bounds

    def lonlat_to_px(lo: float, la: float) -> tuple[float, float]:
        return (
            (lo - min_lon) / (max_lon - min_lon) * width,
            (max_lat - la) / (max_lat - min_lat) * height,
        )

    def px_to_lonlat(col: float, row_px: float) -> tuple[float, float]:
        return (
            min_lon + (col / width) * (max_lon - min_lon),
            max_lat - (row_px / height) * (max_lat - min_lat),
        )

    shp_px = [lonlat_to_px(c[0], c[1]) for c in shp_poly.exterior.coords]

    pos_geo  = _sample_interior_points(shp_poly, n=_BATCH_N_POS)
    pos_geo += _sample_boundary_interior_points_open_geos(shp_poly, n=_BATCH_N_EDGE_POS)
    neg_geo  = _sample_exterior_points_open_geos(shp_poly, n=_BATCH_N_NEG)

    pos_px = [lonlat_to_px(lo_v, la_v) for lo_v, la_v in pos_geo]
    neg_px = [lonlat_to_px(lo_v, la_v) for lo_v, la_v in neg_geo]

    shp_poly_px = Polygon(shp_px).buffer(0) if len(shp_px) >= 3 else None
    shp_bounds  = shp_poly.bounds
    bx1, by1 = lonlat_to_px(shp_bounds[0], shp_bounds[3])
    bx2, by2 = lonlat_to_px(shp_bounds[2], shp_bounds[1])
    pad = _BATCH_BOX_PAD * max(abs(bx2 - bx1), abs(by2 - by1))
    prompt_box = (
        max(0.0, min(bx1, bx2) - pad),
        max(0.0, min(by1, by2) - pad),
        min(float(width - 1), max(bx1, bx2) + pad),
        min(float(height - 1), max(by1, by2) + pad),
    )

    mask, scores = run_open_geos(
        image, pos_px, neg_px,
        predictor=predictor,
        reference_polygon_px=shp_poly_px,
        box_px=prompt_box,
        multimask_output=True,
        skip_set_image=skip_set_image,
    )

    segmentation_score = float(np.max(scores)) if scores.size else 0.0

    seg_poly_px = _mask_to_polygon(mask) if mask is not None else None
    if seg_poly_px is None:
        bx1_f, by1_f = lonlat_to_px(shp_bounds[0], shp_bounds[3])
        bx2_f, by2_f = lonlat_to_px(shp_bounds[2], shp_bounds[1])
        seg_poly_px = Polygon([(bx1_f, by1_f), (bx2_f, by1_f), (bx2_f, by2_f), (bx1_f, by2_f)])

    seg_geo_coords = [px_to_lonlat(*_xy(c)) for c in seg_poly_px.exterior.coords]
    if seg_geo_coords and seg_geo_coords[0] != seg_geo_coords[-1]:
        seg_geo_coords.append(seg_geo_coords[0])

    seg_geo_poly = _to_polygon(Polygon(seg_geo_coords))

    union_area = shp_poly.union(seg_geo_poly).area
    iou = float(shp_poly.intersection(seg_geo_poly).area / union_area) if union_area > 0 else 0.0

    if iou >= _UNCHANGED_THRESHOLD:
        change_type = "unmodified"
    elif iou >= _MODIFIED_THRESHOLD:
        change_type = "modified"
    else:
        change_type = "removed"

    shapefile_area_m2  = float(_area_m2(shp_poly, lat, min_lon, min_lat))
    segmented_area_m2  = float(_area_m2(seg_geo_poly, lat, min_lon, min_lat))
    idx_int = int(building_idx)

    return {
        "type": "FeatureCollection",
        "building_idx": idx_int,
        "features": [
            {
                "type": "Feature",
                "properties": {"source": "shapefile", "building_idx": idx_int, "area_m2": shapefile_area_m2},
                "geometry": {"type": "Polygon", "coordinates": [_polygon_geojson_ring(shp_poly)]},
            },
            {
                "type": "Feature",
                "properties": {
                    "source": "satellite_segmentation",
                    "building_idx": idx_int,
                    "area_m2": segmented_area_m2,
                    "sam_score": segmentation_score,
                },
                "geometry": {"type": "Polygon", "coordinates": [_polygon_geojson_ring(seg_geo_poly)]},
            },
        ],
        "metrics": {
            "iou": iou,
            "change_type": change_type,
            "shapefile_area_m2": shapefile_area_m2,
            "segmented_area_m2": segmented_area_m2,
        },
    }


@geo_mirror_router.post("/segment/batch")
async def segment_batch(
    dataset_key: str | None = Body(default=None, embed=True),
    hashKey: str | None = Body(default=None, embed=True),
    building_indices: list[int] | None = Body(default=None, embed=True),
    max_buildings: int | None = Body(default=None, embed=True),
):
    """
    Batch-segment buildings from the loaded shapefile and classify each as
    unmodified / modified / removed.

    Body (all fields optional):
        building_indices: [0, 5, 12, ...]  — specific indices; omit for all buildings
        max_buildings: 20                  — cap (useful for smoke tests)

    Streams application/x-ndjson. Each line:
        {"done": N, "total": T, "result": { ...GeoJSON... , "metrics": {"iou": 0.91, "change_type": "unmodified", ...}}}

    On per-building error:
        {"done": N, "total": T, "result": {"building_idx": N, "error": "..."}}
    """
    target_dataset_key = dataset_key or hashKey or str(_state.get("dataset_key") or "")
    gdf = _resolve_dataset(dataset_key=target_dataset_key if target_dataset_key else None)
    active_dataset_key = str(_state.get("dataset_key") or "default")

    indices = list(building_indices) if building_indices is not None else list(gdf.index)
    indices = [i for i in indices if i in gdf.index]
    if max_buildings is not None and max_buildings > 0:
        indices = indices[:max_buildings]
    if not indices:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No valid building indices.")

    params_hash = _segment_params_hash()
    cached_rows = list_building_analysis_cache(
        dataset_key=active_dataset_key,
        model_name=_SEGMENT_MODEL_NAME,
        algo_version=_SEGMENT_ALGO_VERSION,
        params_hash=params_hash,
        building_indices=[int(i) for i in indices],
    )
    cached_by_idx: dict[int, dict[str, Any]] = {
        int(item["building_idx"]): item
        for item in cached_rows
        if item.get("feature_collection")
    }
    uncached_indices = [int(i) for i in indices if int(i) not in cached_by_idx]

    # Ensure model is loaded (reuse cached model from /segment/byId if already warm)
    if uncached_indices and (
        _state["open_geos_model"] is None or _state["open_geos_model_type"] != _OPEN_GEOS_MODEL_TYPE
    ):
        logger.info("Loading model for batch: %s", _OPEN_GEOS_MODEL_TYPE)
        _state["open_geos_model"] = _load_open_geos(_OPEN_GEOS_MODEL_TYPE)
        _state["open_geos_model_type"] = _OPEN_GEOS_MODEL_TYPE

    predictor = _state["open_geos_model"]
    total = len(indices)

    # Group buildings by satellite tile — encoder runs once per tile, not per building
    tile_groups: dict[tuple, list[int]] = defaultdict(list)
    for idx in uncached_indices:
        c = gdf.loc[idx].geometry.centroid
        tile_groups[_tile_key(float(c.y), float(c.x))].append(idx)

    logger.info(
        "Batch: total=%d cached=%d uncached=%d tiles=%d",
        total,
        len(cached_by_idx),
        len(uncached_indices),
        len(tile_groups),
    )

    def _stream() -> Iterator[bytes]:
        done_count = 0

        for idx in indices:
            idx_int = int(idx)
            cached_item = cached_by_idx.get(idx_int)
            if cached_item is None:
                continue
            done_count += 1
            payload = {
                "done": done_count,
                "total": total,
                "result": cached_item["feature_collection"],
                "cached": True,
            }
            yield (json.dumps(payload) + "\n").encode()

        for tk, tile_indices in tile_groups.items():
            tile_lat, tile_lon = _tile_center(*tk)
            try:
                tile_img, tile_bounds = fetch_satellite(tile_lat, tile_lon, zoom=19, size=640)
                tile_img = suppress_shadows(tile_img)
                # Encode tile once; all buildings on this tile share the cached features
                predictor.set_image(np.asarray(tile_img.convert("RGB")))
            except Exception as exc:
                for idx in tile_indices:
                    done_count += 1
                    err = {"building_idx": int(idx), "error": f"tile fetch failed: {exc}"}
                    yield (json.dumps({"done": done_count, "total": total, "result": err, "cached": False}) + "\n").encode()
                continue

            for idx in tile_indices:
                done_count += 1
                try:
                    result = _batch_segment_one(
                        gdf, idx, predictor, tile_img, tile_bounds, skip_set_image=True
                    )
                    _cache_segmentation_payload(active_dataset_key, gdf, int(idx), result)
                except Exception as exc:
                    logger.warning("Batch: building %s failed: %s", idx, exc)
                    result = {"building_idx": int(idx), "error": str(exc)}
                yield (json.dumps({"done": done_count, "total": total, "result": result, "cached": False}) + "\n").encode()

    return StreamingResponse(
        _stream(),
        media_type="application/x-ndjson",
        headers={
            "X-Total-Buildings": str(total),
            "X-Dataset-Key": active_dataset_key,
            "X-Cache-Hits": str(len(cached_by_idx)),
        },
    )


@geo_mirror_router.get("/segment/batch/view")
async def segment_batch_view(
    dataset_key: str | None = None,
    hashKey: str | None = None,
    source: str = "segmentation",
    max_buildings: int | None = None,
):
    """
    Return cached batch segmentation polygons for frontend visualization.

    source:
      - segmentation -> satellite_segmentation polygon
      - shapefile    -> shapefile polygon
    """
    source_norm = (source or "segmentation").strip().lower()
    if source_norm not in {"segmentation", "shapefile"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="source must be one of: segmentation, shapefile",
        )

    target_dataset_key = dataset_key or hashKey or str(_state.get("dataset_key") or "")
    if not target_dataset_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="dataset_key (or hashKey) is required.",
        )

    _resolve_dataset(dataset_key=target_dataset_key)
    active_dataset_key = str(_state.get("dataset_key") or "default")
    feature_source = "satellite_segmentation" if source_norm == "segmentation" else "shapefile"

    cached_rows = list_building_analysis_cache(
        dataset_key=active_dataset_key,
        model_name=_SEGMENT_MODEL_NAME,
        algo_version=_SEGMENT_ALGO_VERSION,
        params_hash=_segment_params_hash(),
        building_indices=None,
    )

    if not cached_rows:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No cached batch segmentation found for dataset. Run /api/segment/batch first.",
        )

    rows = cached_rows
    if max_buildings is not None and max_buildings > 0:
        rows = rows[:max_buildings]

    features: list[dict[str, Any]] = []
    for item in rows:
        fc = item.get("feature_collection") or {}
        row_features = fc.get("features") or []
        metrics = fc.get("metrics") or {}
        selected = None
        for feat in row_features:
            props = feat.get("properties") or {}
            if props.get("source") == feature_source:
                selected = feat
                break
        if selected is None:
            continue
        geometry = selected.get("geometry")
        if not geometry:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "building_idx": int(item["building_idx"]),
                    "change_type": metrics.get("change_type"),
                    "source": feature_source,
                },
                "geometry": geometry,
            }
        )

    return {
        "status": "ok",
        "dataset_key": active_dataset_key,
        "source": source_norm,
        "total": len(features),
        "features": features,
    }


async def process_zip_file(zip_path: str, dataset_key: str):
    """Background task to process uploaded zip file."""
    temp_dir = str(Path(zip_path).parent)
    try:
        logger.info("Processing zip file: %s (dataset_key=%s)", zip_path, dataset_key)

        extract_folder = os.path.join(temp_dir, "extracted")
        processor = ShapeFileProcessor(zip_path, extract_folder=extract_folder)
        processor.unzip()
        gdf = processor.load_shapefile()

        gdf_4326 = gdf.to_crs(epsg=4326)
        _state["dataset_key"] = dataset_key
        _state["gdf"] = gdf_4326
        _state["shapefile_name"] = Path(zip_path).stem   # e.g. "onahama_buildings"

        min_lon, min_lat, max_lon, max_lat = gdf_4326.total_bounds
        center_lon = float((min_lon + max_lon) / 2.0)
        center_lat = float((min_lat + max_lat) / 2.0)

        upsert_dataset_cache(
            dataset_key=dataset_key,
            dataframe=gdf_4326.to_json(),
            lat=center_lat,
            lon=center_lon,
            state_values={"shapefile_name": _state["shapefile_name"]},
        )
        (_state.get("failed_dataset_errors") or {}).pop(dataset_key, None)
        _state["pending_dataset_keys"].discard(dataset_key)

        logger.info("Loaded %s buildings from shapefile", len(gdf))
    except Exception as exc:
        logger.error("Failed to process zip file: %s", exc)
        _state["failed_dataset_errors"][dataset_key] = str(exc)
        _state["pending_dataset_keys"].discard(dataset_key)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info("Cleaned up temp directory: %s", temp_dir)


@asynccontextmanager
async def service_lifespan():
    """Service lifespan context manager for cleanup."""
    init_db()
    _warm_models_on_startup()
    yield
    _state["dataset_key"] = None
    _state["gdf"] = None
    _state["shapefile_name"] = None
    _state["sam_model"] = None
    _state["open_geos_model"] = None
    _state["open_geos_model_type"] = None
    _state["pending_dataset_keys"] = set()
    _state["failed_dataset_errors"] = {}
    _state["filter_result_cache"] = {}
    _state["proximity_cache"] = {"road": {}, "nature": {}, "roof": {}}
    logger.info("Service shutdown — state cleared")
