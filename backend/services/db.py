"""SQLite helpers for local dataset cache storage."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DB_PATH = _PROJECT_ROOT / "cache" / "geo_mirror.sqlite3"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def db_path() -> Path:
    path = _DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create required local tables if they do not exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets_cache (
                dataset_key TEXT PRIMARY KEY,
                dataframe TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                state_values TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS building_analysis_cache (
                dataset_key TEXT NOT NULL,
                building_idx INTEGER NOT NULL,
                report_key TEXT NOT NULL,
                model_name TEXT NOT NULL,
                algo_version TEXT NOT NULL,
                params_hash TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                shp_area_m2 REAL NOT NULL,
                sam_area_m2 REAL NOT NULL,
                iou REAL NOT NULL,
                score REAL NOT NULL,
                status TEXT NOT NULL,
                feature_collection_json TEXT NOT NULL,
                panel_png BLOB,
                error_text TEXT,
                computed_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (dataset_key, building_idx, model_name, algo_version, params_hash)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS report_runs_cache (
                report_key TEXT PRIMARY KEY,
                dataset_key TEXT NOT NULL,
                config_hash TEXT,
                request_json TEXT NOT NULL,
                model_name TEXT NOT NULL,
                algo_version TEXT NOT NULL,
                params_hash TEXT NOT NULL,
                thresholds_json TEXT NOT NULL,
                total_buildings INTEGER NOT NULL,
                analysed_buildings INTEGER NOT NULL,
                unchanged_count INTEGER NOT NULL,
                modified_count INTEGER NOT NULL,
                removed_count INTEGER NOT NULL,
                added_count INTEGER NOT NULL,
                mean_iou REAL NOT NULL,
                bounds_json TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS report_artifacts_cache (
                report_key TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                artifact_blob BLOB NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (report_key, artifact_type)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS filter_results_cache (
                dataset_key TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (dataset_key, cache_key)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS roof_color_cache (
                dataset_key TEXT NOT NULL,
                building_idx INTEGER NOT NULL,
                roof_color TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (dataset_key, building_idx)
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_building_analysis_dataset
            ON building_analysis_cache (dataset_key)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_report_runs_dataset
            ON report_runs_cache (dataset_key)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_filter_results_dataset
            ON filter_results_cache (dataset_key)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_roof_color_dataset_color
            ON roof_color_cache (dataset_key, roof_color)
            """
        )
        conn.commit()


def upsert_dataset_cache(
    dataset_key: str,
    dataframe: str,
    lat: float,
    lon: float,
    state_values: dict[str, Any] | None = None,
) -> None:
    """Insert or update a dataset cache record."""
    now = _utc_now_iso()
    payload = json.dumps(state_values or {}, ensure_ascii=True)

    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO datasets_cache (
                dataset_key, dataframe, lat, lon, state_values, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_key) DO UPDATE SET
                dataframe=excluded.dataframe,
                lat=excluded.lat,
                lon=excluded.lon,
                state_values=excluded.state_values,
                updated_at=excluded.updated_at
            """,
            (dataset_key, dataframe, lat, lon, payload, now, now),
        )
        conn.commit()


def get_dataset_cache(dataset_key: str) -> dict[str, Any] | None:
    """Return one dataset cache row or None when not found."""
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT dataset_key, dataframe, lat, lon, state_values, created_at, updated_at
            FROM datasets_cache
            WHERE dataset_key = ?
            """,
            (dataset_key,),
        ).fetchone()

    if row is None:
        return None

    result = dict(row)
    try:
        result["state_values"] = json.loads(result["state_values"])
    except (TypeError, json.JSONDecodeError):
        result["state_values"] = {}
    return result


def list_datasets_cache(limit: int = 100) -> list[dict[str, Any]]:
    """List dataset cache rows ordered by most recent update."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT dataset_key, lat, lon, state_values, created_at, updated_at
            FROM datasets_cache
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    items: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["state_values"] = json.loads(item["state_values"])
        except (TypeError, json.JSONDecodeError):
            item["state_values"] = {}
        items.append(item)
    return items


def upsert_building_analysis_cache(
    dataset_key: str,
    building_idx: int,
    report_key: str,
    model_name: str,
    algo_version: str,
    params_hash: str,
    lat: float,
    lon: float,
    shp_area_m2: float,
    sam_area_m2: float,
    iou: float,
    score: float,
    status: str,
    feature_collection: dict[str, Any],
    panel_png: bytes | None = None,
    error_text: str | None = None,
) -> None:
    """Insert or update one per-building analysis cache row."""
    now = _utc_now_iso()
    feature_json = json.dumps(feature_collection, ensure_ascii=True)

    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO building_analysis_cache (
                dataset_key, building_idx, report_key, model_name, algo_version, params_hash,
                lat, lon, shp_area_m2, sam_area_m2, iou, score, status,
                feature_collection_json, panel_png, error_text, computed_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_key, building_idx, model_name, algo_version, params_hash) DO UPDATE SET
                report_key=excluded.report_key,
                lat=excluded.lat,
                lon=excluded.lon,
                shp_area_m2=excluded.shp_area_m2,
                sam_area_m2=excluded.sam_area_m2,
                iou=excluded.iou,
                score=excluded.score,
                status=excluded.status,
                feature_collection_json=excluded.feature_collection_json,
                panel_png=excluded.panel_png,
                error_text=excluded.error_text,
                updated_at=excluded.updated_at
            """,
            (
                dataset_key,
                int(building_idx),
                report_key,
                model_name,
                algo_version,
                params_hash,
                float(lat),
                float(lon),
                float(shp_area_m2),
                float(sam_area_m2),
                float(iou),
                float(score),
                status,
                feature_json,
                panel_png,
                error_text,
                now,
                now,
            ),
        )
        conn.commit()


def get_building_analysis_cache(
    dataset_key: str,
    building_idx: int,
    model_name: str,
    algo_version: str,
    params_hash: str,
) -> dict[str, Any] | None:
    """Return one cached building analysis row matching cache identity."""
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM building_analysis_cache
            WHERE dataset_key = ?
              AND building_idx = ?
              AND model_name = ?
              AND algo_version = ?
              AND params_hash = ?
            """,
            (dataset_key, int(building_idx), model_name, algo_version, params_hash),
        ).fetchone()

    if row is None:
        return None
    result = dict(row)
    try:
        result["feature_collection"] = json.loads(result["feature_collection_json"])
    except (TypeError, json.JSONDecodeError):
        result["feature_collection"] = None
    return result


def list_building_analysis_cache(
    dataset_key: str,
    model_name: str,
    algo_version: str,
    params_hash: str,
    building_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Return cached building analysis rows for a dataset and cache identity."""
    with _connect() as conn:
        if building_indices:
            placeholders = ",".join("?" for _ in building_indices)
            query = f"""
                SELECT *
                FROM building_analysis_cache
                WHERE dataset_key = ?
                  AND model_name = ?
                  AND algo_version = ?
                  AND params_hash = ?
                  AND building_idx IN ({placeholders})
                ORDER BY building_idx
            """
            params: tuple[Any, ...] = (
                dataset_key,
                model_name,
                algo_version,
                params_hash,
                *[int(x) for x in building_indices],
            )
            rows = conn.execute(query, params).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT *
                FROM building_analysis_cache
                WHERE dataset_key = ?
                  AND model_name = ?
                  AND algo_version = ?
                  AND params_hash = ?
                ORDER BY building_idx
                """,
                (dataset_key, model_name, algo_version, params_hash),
            ).fetchall()

    items: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["feature_collection"] = json.loads(item["feature_collection_json"])
        except (TypeError, json.JSONDecodeError):
            item["feature_collection"] = None
        items.append(item)
    return items


def upsert_report_run_cache(
    report_key: str,
    dataset_key: str,
    request_json: dict[str, Any],
    model_name: str,
    algo_version: str,
    params_hash: str,
    thresholds_json: dict[str, Any],
    total_buildings: int,
    analysed_buildings: int,
    unchanged_count: int,
    modified_count: int,
    removed_count: int,
    added_count: int,
    mean_iou: float,
    bounds_json: dict[str, Any],
    config_hash: str | None = None,
) -> None:
    """Insert/update summary row for one report key."""
    now = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO report_runs_cache (
                report_key, dataset_key, config_hash, request_json, model_name, algo_version,
                params_hash, thresholds_json, total_buildings, analysed_buildings,
                unchanged_count, modified_count, removed_count, added_count,
                mean_iou, bounds_json, generated_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_key) DO UPDATE SET
                dataset_key=excluded.dataset_key,
                config_hash=excluded.config_hash,
                request_json=excluded.request_json,
                model_name=excluded.model_name,
                algo_version=excluded.algo_version,
                params_hash=excluded.params_hash,
                thresholds_json=excluded.thresholds_json,
                total_buildings=excluded.total_buildings,
                analysed_buildings=excluded.analysed_buildings,
                unchanged_count=excluded.unchanged_count,
                modified_count=excluded.modified_count,
                removed_count=excluded.removed_count,
                added_count=excluded.added_count,
                mean_iou=excluded.mean_iou,
                bounds_json=excluded.bounds_json,
                generated_at=excluded.generated_at,
                updated_at=excluded.updated_at
            """,
            (
                report_key,
                dataset_key,
                config_hash,
                json.dumps(request_json, ensure_ascii=True),
                model_name,
                algo_version,
                params_hash,
                json.dumps(thresholds_json, ensure_ascii=True),
                int(total_buildings),
                int(analysed_buildings),
                int(unchanged_count),
                int(modified_count),
                int(removed_count),
                int(added_count),
                float(mean_iou),
                json.dumps(bounds_json, ensure_ascii=True),
                now,
                now,
            ),
        )
        conn.commit()


def get_report_run_cache(report_key: str) -> dict[str, Any] | None:
    """Return one report run cache row."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM report_runs_cache WHERE report_key = ?",
            (report_key,),
        ).fetchone()

    if row is None:
        return None

    item = dict(row)
    for key in ("request_json", "thresholds_json", "bounds_json"):
        try:
            item[key] = json.loads(item[key])
        except (TypeError, json.JSONDecodeError):
            item[key] = {}
    return item


def upsert_report_artifact_cache(
    report_key: str,
    artifact_type: str,
    mime_type: str,
    artifact_blob: bytes,
) -> None:
    """Insert/update binary artifact for a report key."""
    now = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO report_artifacts_cache (
                report_key, artifact_type, mime_type, artifact_blob, size_bytes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_key, artifact_type) DO UPDATE SET
                mime_type=excluded.mime_type,
                artifact_blob=excluded.artifact_blob,
                size_bytes=excluded.size_bytes,
                created_at=excluded.created_at
            """,
            (report_key, artifact_type, mime_type, artifact_blob, len(artifact_blob), now),
        )
        conn.commit()


def get_report_artifact_cache(report_key: str, artifact_type: str) -> dict[str, Any] | None:
    """Return one binary artifact cache row."""
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT report_key, artifact_type, mime_type, artifact_blob, size_bytes, created_at
            FROM report_artifacts_cache
            WHERE report_key = ? AND artifact_type = ?
            """,
            (report_key, artifact_type),
        ).fetchone()

    if row is None:
        return None
    return dict(row)


def upsert_filter_result_cache(dataset_key: str, cache_key: str, response: dict[str, Any]) -> None:
    """Insert/update one cached filter response."""
    now = _utc_now_iso()
    payload = json.dumps(response, ensure_ascii=True)
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO filter_results_cache (
                dataset_key, cache_key, response_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(dataset_key, cache_key) DO UPDATE SET
                response_json=excluded.response_json,
                updated_at=excluded.updated_at
            """,
            (dataset_key, cache_key, payload, now, now),
        )
        conn.commit()


def get_filter_result_cache(dataset_key: str, cache_key: str) -> dict[str, Any] | None:
    """Return one cached filter response."""
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT response_json
            FROM filter_results_cache
            WHERE dataset_key = ? AND cache_key = ?
            """,
            (dataset_key, cache_key),
        ).fetchone()

    if row is None:
        return None
    try:
        return json.loads(row["response_json"])
    except (TypeError, json.JSONDecodeError):
        return None


def upsert_roof_color_cache(dataset_key: str, labels_by_index: dict[int, str]) -> None:
    """Insert/update per-building roof color labels for a dataset."""
    if not labels_by_index:
        return
    now = _utc_now_iso()
    rows = [
        (dataset_key, int(idx), str(color), now, now)
        for idx, color in labels_by_index.items()
    ]
    with _connect() as conn:
        conn.executemany(
            """
            INSERT INTO roof_color_cache (
                dataset_key, building_idx, roof_color, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(dataset_key, building_idx) DO UPDATE SET
                roof_color=excluded.roof_color,
                updated_at=excluded.updated_at
            """,
            rows,
        )
        conn.commit()


def get_roof_color_cache(dataset_key: str) -> dict[int, str]:
    """Return cached roof color labels for one dataset keyed by building_idx."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT building_idx, roof_color
            FROM roof_color_cache
            WHERE dataset_key = ?
            """,
            (dataset_key,),
        ).fetchall()
    return {int(r["building_idx"]): str(r["roof_color"]) for r in rows}


def count_roof_color_cache(dataset_key: str) -> int:
    """Return number of cached roof-color labels for a dataset."""
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM roof_color_cache
            WHERE dataset_key = ?
            """,
            (dataset_key,),
        ).fetchone()
    if row is None:
        return 0
    return int(row["n"])


def delete_dataset_cache(dataset_key: str) -> bool:
    """
    Delete one dataset and its related cached artifacts.

    Returns True when the dataset existed in datasets_cache.
    """
    with _connect() as conn:
        report_rows = conn.execute(
            """
            SELECT report_key
            FROM report_runs_cache
            WHERE dataset_key = ?
            """,
            (dataset_key,),
        ).fetchall()
        report_keys = [str(r["report_key"]) for r in report_rows]

        if report_keys:
            placeholders = ",".join("?" for _ in report_keys)
            conn.execute(
                f"DELETE FROM report_artifacts_cache WHERE report_key IN ({placeholders})",
                tuple(report_keys),
            )

        # Backward compatibility for older cache keys that used report_key == dataset_key.
        conn.execute(
            "DELETE FROM report_artifacts_cache WHERE report_key = ?",
            (dataset_key,),
        )

        cur = conn.execute(
            "DELETE FROM datasets_cache WHERE dataset_key = ?",
            (dataset_key,),
        )
        existed = cur.rowcount > 0

        conn.execute(
            "DELETE FROM building_analysis_cache WHERE dataset_key = ?",
            (dataset_key,),
        )
        conn.execute(
            "DELETE FROM report_runs_cache WHERE dataset_key = ? OR report_key = ?",
            (dataset_key, dataset_key),
        )
        conn.execute(
            "DELETE FROM filter_results_cache WHERE dataset_key = ?",
            (dataset_key,),
        )
        conn.execute(
            "DELETE FROM roof_color_cache WHERE dataset_key = ?",
            (dataset_key,),
        )
        conn.commit()
    return existed
