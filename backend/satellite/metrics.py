"""
Evaluation metrics for building segmentation.

Implements all metrics from Table 3 of:
    Dabove et al. (2024) "Revolutionizing urban mapping: deep learning and
    data fusion strategies for accurate building footprint segmentation"
    Scientific Reports 14, 13510.

Pixel-level metrics (from confusion matrix on binary masks):
    - Precision = TP / (TP + FP)
    - Recall = TP / (TP + FN)
    - F1 = 2·P·R / (P + R)
    - IoU = TP / (TP + FP + FN)
    - Accuracy = (TP + TN) / (TP + TN + FP + FN)

Polygon-level metrics (for comparing extracted polygons vs shapefile):
    - Per-polygon IoU between detected polygon and matched ground-truth polygon
    - Change classification: added / removed / modified (based on IoU threshold)
    - Aggregate statistics across all buildings
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from shapely.geometry import Polygon

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data class for storing metric results
# ---------------------------------------------------------------------------

@dataclass
class SegmentationMetrics:
    """Container for all segmentation evaluation metrics."""
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    iou: float = 0.0
    accuracy: float = 0.0

    # Confusion matrix counts (for debugging / transparency)
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __str__(self) -> str:
        return (
            f"Precision={self.precision:.4f}  Recall={self.recall:.4f}  "
            f"F1={self.f1:.4f}  IoU={self.iou:.4f}  Accuracy={self.accuracy:.4f}"
        )

    def to_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "iou": round(self.iou, 4),
            "accuracy": round(self.accuracy, 4),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
        }


@dataclass
class ChangeDetectionResult:
    """Result of comparing a detected building polygon against the shapefile."""
    building_id: str
    change_type: str          # "unchanged" | "modified" | "removed" | "added"
    iou: float                # polygon-level IoU with matched GT polygon
    area_gt_m2: float = 0.0   # ground-truth area in approximate square metres
    area_pred_m2: float = 0.0 # detected area in approximate square metres
    area_diff_m2: float = 0.0 # signed difference (pred - gt)


# ---------------------------------------------------------------------------
# Pixel-level metrics
# ---------------------------------------------------------------------------

def compute_pixel_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> SegmentationMetrics:
    """Compute all pixel-level metrics from binary prediction and ground-truth.

    Paper equations (Section "Evaluation metrics"):
        Precision = TP / (TP + FP)
        Recall    = TP / (TP + FN)
        F1        = 2 · Precision · Recall / (Precision + Recall)
        IoU       = TP / (TP + FP + FN)
        Accuracy  = (TP + TN) / (TP + TN + FP + FN)

    Args:
        pred_mask: (H, W) binary array {0, 1}  — model output after threshold.
        gt_mask:   (H, W) binary array {0, 1}  — ground-truth building mask.

    Returns:
        SegmentationMetrics dataclass with all five metrics plus raw counts.
    """
    pred = pred_mask.astype(bool).ravel()
    gt   = gt_mask.astype(bool).ravel()

    tp = int(np.logical_and(pred,  gt).sum())
    fp = int(np.logical_and(pred,  ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    iou       = tp / (tp + fp + fn + eps)
    accuracy  = (tp + tn) / (tp + tn + fp + fn + eps)

    return SegmentationMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        iou=iou,
        accuracy=accuracy,
        tp=tp, fp=fp, fn=fn, tn=tn,
    )


def batch_pixel_metrics(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
) -> SegmentationMetrics:
    """Compute aggregate pixel metrics over a batch of image-mask pairs.

    Accumulates raw TP/FP/FN/TN counts across all pairs before computing
    the final metrics (micro-average — treats all pixels equally).

    Args:
        pred_masks: List of (H, W) binary arrays.
        gt_masks:   List of (H, W) binary arrays (same order).

    Returns:
        Single SegmentationMetrics averaged over the full batch.
    """
    total_tp = total_fp = total_fn = total_tn = 0
    for pred, gt in zip(pred_masks, gt_masks):
        m = compute_pixel_metrics(pred, gt)
        total_tp += m.tp
        total_fp += m.fp
        total_fn += m.fn
        total_tn += m.tn

    eps = 1e-8
    precision = total_tp / (total_tp + total_fp + eps)
    recall    = total_tp / (total_tp + total_fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    iou       = total_tp / (total_tp + total_fp + total_fn + eps)
    accuracy  = (total_tp + total_tn) / (
        total_tp + total_tn + total_fp + total_fn + eps
    )
    return SegmentationMetrics(
        precision=precision, recall=recall, f1=f1,
        iou=iou, accuracy=accuracy,
        tp=total_tp, fp=total_fp, fn=total_fn, tn=total_tn,
    )


# ---------------------------------------------------------------------------
# Polygon-level IoU
# ---------------------------------------------------------------------------

def polygon_iou(poly_a: Polygon, poly_b: Polygon) -> float:
    """Intersection over Union between two Shapely polygons.

    IoU = Area(A ∩ B) / Area(A ∪ B)

    Returns 0.0 if both polygons are empty or their union has zero area.
    """
    if poly_a.is_empty or poly_b.is_empty:
        return 0.0
    intersection = poly_a.intersection(poly_b).area
    union = poly_a.union(poly_b).area
    if union < 1e-12:
        return 0.0
    return float(intersection / union)


# ---------------------------------------------------------------------------
# Change detection: compare detected polygons vs ground-truth shapefile
# ---------------------------------------------------------------------------

# IoU thresholds used to classify change type
_UNCHANGED_THRESHOLD = 0.85   # IoU ≥ 0.85 → no significant change
_MODIFIED_THRESHOLD  = 0.10   # 0.10 ≤ IoU < 0.85 → building modified
# IoU < 0.10 → building effectively removed (or completely replaced)


def _approx_area_m2(polygon: Polygon) -> float:
    """Approximate polygon area in square metres using a degree-to-metre
    conversion at the polygon centroid latitude.

    This is a fast approximation suitable for small areas (< 1 km²).
    For precise areas, reproject to a local metric CRS first.
    """
    import math
    centroid = polygon.centroid
    lat_rad = math.radians(centroid.y)
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(lat_rad)
    # Scale the degree-unit area to m²
    return polygon.area * m_per_deg_lat * m_per_deg_lon


def compare_with_shapefile(
    detected_polygons: list[Polygon],
    gt_polygons: list[Polygon],
    gt_building_ids: list[str] | None = None,
    unchanged_iou: float = _UNCHANGED_THRESHOLD,
    modified_iou: float = _MODIFIED_THRESHOLD,
) -> dict:
    """Compare a list of detected building polygons against ground-truth
    shapefile polygons and classify each building's change status.

    Matching strategy:
        For each ground-truth polygon, find the detected polygon with the
        highest IoU.  If no detected polygon overlaps (IoU = 0), the building
        is classified as "removed".  Detected polygons with no match are
        classified as "added".

    Change classification (mirrors the paper's use case):
        - IoU ≥ unchanged_iou (0.85) → "unchanged"
        - modified_iou ≤ IoU < unchanged_iou → "modified"  (blue on map)
        - IoU < modified_iou → "removed"                   (red on map)
        - Detected with no GT match → "added"               (green on map)

    Args:
        detected_polygons:  Output of segment_buildings() or mask_to_polygons().
        gt_polygons:        Ground-truth Shapely polygons from the shapefile.
        gt_building_ids:    Optional list of building IDs matching gt_polygons.
                            Defaults to ["bldg_0", "bldg_1", ...].
        unchanged_iou:      IoU threshold above which a building is "unchanged".
        modified_iou:       IoU threshold below which a building is "removed".

    Returns:
        dict with keys:
            "results":   List of ChangeDetectionResult dataclass instances.
            "summary":   Counts of each change type.
            "metrics":   Pixel-equivalent SegmentationMetrics (from polygon IoU).
    """
    from shapely.strtree import STRtree

    if gt_building_ids is None:
        gt_building_ids = [f"bldg_{i}" for i in range(len(gt_polygons))]

    results: list[ChangeDetectionResult] = []
    matched_detected: set[int] = set()

    # Build spatial index on detected polygons for fast lookup
    if detected_polygons:
        tree = STRtree(detected_polygons)
    else:
        tree = None

    # --- Match each GT polygon to the best detected polygon ---
    for gt_poly, bldg_id in zip(gt_polygons, gt_building_ids):
        if gt_poly.is_empty:
            continue

        best_iou = 0.0
        best_det_idx = -1

        if tree is not None:
            # Candidate detected polygons that intersect the GT bounding box
            candidates = tree.query(gt_poly)
            for det_idx in candidates:
                det_poly = detected_polygons[det_idx]
                iou = polygon_iou(gt_poly, det_poly)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = int(det_idx)

        if best_iou >= unchanged_iou:
            change_type = "unchanged"
        elif best_iou >= modified_iou:
            change_type = "modified"
        else:
            change_type = "removed"

        if best_det_idx >= 0:
            matched_detected.add(best_det_idx)
            pred_area = _approx_area_m2(detected_polygons[best_det_idx])
        else:
            pred_area = 0.0

        gt_area = _approx_area_m2(gt_poly)

        results.append(ChangeDetectionResult(
            building_id=bldg_id,
            change_type=change_type,
            iou=best_iou,
            area_gt_m2=gt_area,
            area_pred_m2=pred_area,
            area_diff_m2=pred_area - gt_area,
        ))

    # --- Unmatched detected polygons → "added" buildings ---
    for det_idx, det_poly in enumerate(detected_polygons):
        if det_idx not in matched_detected:
            results.append(ChangeDetectionResult(
                building_id=f"new_{det_idx}",
                change_type="added",
                iou=0.0,
                area_gt_m2=0.0,
                area_pred_m2=_approx_area_m2(det_poly),
                area_diff_m2=_approx_area_m2(det_poly),
            ))

    # --- Summary counts ---
    summary = {"unchanged": 0, "modified": 0, "removed": 0, "added": 0}
    for r in results:
        summary[r.change_type] += 1

    logger.info(
        "Change detection: unchanged=%d, modified=%d, removed=%d, added=%d",
        summary["unchanged"], summary["modified"],
        summary["removed"], summary["added"],
    )

    # --- Aggregate IoU as a scalar quality measure ---
    matched_ious = [r.iou for r in results if r.change_type != "removed"]
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return {
        "results": results,
        "summary": summary,
        "mean_iou": round(mean_iou, 4),
    }


def results_to_geojson(
    change_results: list[ChangeDetectionResult],
    gt_polygons: list[Polygon],
    gt_building_ids: list[str] | None = None,
) -> dict:
    """Convert change detection results to a GeoJSON FeatureCollection.

    Each feature carries:
        building_id, change_type, iou, area_gt_m2, area_pred_m2, area_diff_m2

    change_type colour convention (from problem statement):
        "removed"   → red    (#ff4444)
        "added"     → green  (#44ff44)
        "modified"  → blue   (#4444ff)
        "unchanged" → grey   (#888888)
    """
    COLOURS = {
        "removed":   "#ff4444",
        "added":     "#44ff44",
        "modified":  "#4444ff",
        "unchanged": "#888888",
    }

    if gt_building_ids is None:
        gt_building_ids = [f"bldg_{i}" for i in range(len(gt_polygons))]

    # Map building_id → result for fast lookup
    result_map = {r.building_id: r for r in change_results}

    features = []
    for poly, bldg_id in zip(gt_polygons, gt_building_ids):
        r = result_map.get(bldg_id)
        if r is None:
            continue
        features.append({
            "type": "Feature",
            "geometry": poly.__geo_interface__,
            "properties": {
                "building_id": r.building_id,
                "change_type": r.change_type,
                "colour": COLOURS.get(r.change_type, "#888888"),
                "iou": round(r.iou, 4),
                "area_gt_m2": round(r.area_gt_m2, 1),
                "area_pred_m2": round(r.area_pred_m2, 1),
                "area_diff_m2": round(r.area_diff_m2, 1),
            },
        })

    return {"type": "FeatureCollection", "features": features}
