"""
Building segmentation and change detection from satellite imagery.

Pipeline:
    1. fetch_satellite(lat, lon)         → PIL image + bounds
    2. infer.py / segment_buildings()    → building polygons (GeoJSON)
    3. compare_with_shapefile()          → change detection results

Fine-tuning workflow (adapts model to target area):
    finetune_prep  →  finetune  →  infer --weights best.pt
"""

from .fetch_satellite import fetch_satellite
# from .metrics import (
#     ChangeDetectionResult,
#     SegmentationMetrics,
#     compare_with_shapefile,
#     polygon_iou,
#     results_to_geojson,
# )

__all__ = [
    "fetch_satellite",
    # "ChangeDetectionResult",
    # "SegmentationMetrics",
    # "compare_with_shapefile",
    # "polygon_iou",
    # "results_to_geojson",
]
