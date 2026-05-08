# DATABASE (V0)

This branch is contract-focused. For now we document only the minimum cache table needed for dataset switching.

## Table: `datasets_cache`

Purpose:
- Store one uploaded dataset per `dataset_key` (SHA-256).
- Keep dataset geometry + key frontend state values that should be restored when user switches files.
- Exclude model objects (`sam_model`, predictors), which remain process memory cache.

Columns:
- `dataset_key` (`TEXT`, primary key): deterministic SHA-256 key from uploaded zip.
- `dataframe` (`TEXT`, not null): serialized dataframe payload (for example GeoJSON text).
- `lat` (`REAL`, not null): default/last known latitude center for this dataset.
- `lon` (`REAL`, not null): default/last known longitude center for this dataset.
- `state_values` (`TEXT`, not null): JSON object of UI/backend state values to rehydrate when dataset is selected.
- `created_at` (`TEXT`, not null): ISO-8601 timestamp.
- `updated_at` (`TEXT`, not null): ISO-8601 timestamp.

Notes:
- `state_values` is intentionally flexible in V0.
- Recommended examples inside `state_values`: selected building id, last marker position, last filter inputs, last filter result snapshot.

## Report Caching (Planned, V0)

Report generation should reuse cached outputs so repeated report builds are fast.

### Key rule

- `report_key` uses the same value as `dataset_key` in V0.
- This means one canonical report per dataset.
- Optional `config_hash` is kept for future extension (for multiple report configs per dataset later).

## Table: `building_analysis_cache`

Purpose:
- Cache expensive per-building analysis used by report generation.
- Avoid re-running segmentation/comparison every time a report is requested.

Columns:
- `dataset_key` (`TEXT`, not null)
- `building_idx` (`INTEGER`, not null)
- `report_key` (`TEXT`, not null)  # same value as `dataset_key` in V0
- `model_name` (`TEXT`, not null)
- `algo_version` (`TEXT`, not null)
- `params_hash` (`TEXT`, not null)
- `lat` (`REAL`, not null)
- `lon` (`REAL`, not null)
- `shp_area_m2` (`REAL`, not null)
- `sam_area_m2` (`REAL`, not null)
- `iou` (`REAL`, not null)
- `score` (`REAL`, not null)
- `status` (`TEXT`, not null)  # unchanged | modified | removed | added | error
- `feature_collection_json` (`TEXT`, not null)
- `panel_png` (`BLOB`, nullable)
- `error_text` (`TEXT`, nullable)
- `computed_at` (`TEXT`, not null)
- `updated_at` (`TEXT`, not null)

Primary key:
- (`dataset_key`, `building_idx`, `model_name`, `algo_version`, `params_hash`)

## Table: `report_runs_cache`

Purpose:
- Store report-level summary/metadata for quick report lookup and reuse.

Columns:
- `report_key` (`TEXT`, primary key)  # equals `dataset_key` in V0
- `dataset_key` (`TEXT`, not null)
- `config_hash` (`TEXT`, nullable)  # reserved for future multi-config reports
- `request_json` (`TEXT`, not null)
- `model_name` (`TEXT`, not null)
- `algo_version` (`TEXT`, not null)
- `params_hash` (`TEXT`, not null)
- `thresholds_json` (`TEXT`, not null)
- `total_buildings` (`INTEGER`, not null)
- `analysed_buildings` (`INTEGER`, not null)
- `unchanged_count` (`INTEGER`, not null)
- `modified_count` (`INTEGER`, not null)
- `removed_count` (`INTEGER`, not null)
- `added_count` (`INTEGER`, not null)
- `mean_iou` (`REAL`, not null)
- `bounds_json` (`TEXT`, not null)
- `generated_at` (`TEXT`, not null)
- `updated_at` (`TEXT`, not null)

## Table: `report_artifacts_cache`

Purpose:
- Store final generated artifacts so repeat download is near-instant.

Columns:
- `report_key` (`TEXT`, not null)
- `artifact_type` (`TEXT`, not null)  # pdf | map_png | chart_png
- `mime_type` (`TEXT`, not null)
- `artifact_blob` (`BLOB`, not null)
- `size_bytes` (`INTEGER`, not null)
- `created_at` (`TEXT`, not null)

Primary key:
- (`report_key`, `artifact_type`)
