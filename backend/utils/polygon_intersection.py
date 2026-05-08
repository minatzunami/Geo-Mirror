"""
Given two Shapely polygons, compute and return:
  1. Intersection  — area covered by both
  2. Poly1 only    — ALL pieces of polygon 1 not in the intersection
  3. Poly2 only    — ALL pieces of polygon 2 not in the intersection

Output JSON format
------------------
  {
    "intersection": { GeoJSON Feature },
    "disjoint": [
        { GeoJSON Feature },   ← piece from poly1
        { GeoJSON Feature },   ← piece from poly1
        { GeoJSON Feature },   ← piece from poly2
        ...
    ]
  }
"""

import json
from dataclasses import dataclass
from typing import Optional

from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import unary_union


# Data container

@dataclass
class PolygonTriple:
    shp_polygon:  Polygon
    sam_polygon:  Polygon
    intersection: Optional[Polygon]   # single polygon (the overlap region)
    shp_only:     list[Polygon]       # ALL disjoint pieces from shp
    sam_only:     list[Polygon]       # ALL disjoint pieces from sam
    iou:          float


# Helpers

def _clean(poly: Polygon) -> Polygon:
    """Ensure a polygon is valid."""
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def _largest(geom) -> Optional[Polygon]:
    """Return the largest polygon from a (Multi)Polygon, or None if empty."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    return None


def _all_pieces(geom) -> list[Polygon]:
    """
    Return ALL polygon pieces from a geometry.
    If it's a MultiPolygon, return all sub-polygons.
    If it's a single Polygon, return it in a list.
    If empty or None, return [].

    Example: two triangles intersecting gives 4 disjoint pieces total
    (2 from each triangle), this function returns all 4.
    """
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type == "MultiPolygon":
        return list(geom.geoms)
    return []


def _poly_to_feature(poly: Polygon, properties: dict) -> dict:
    """Convert a Shapely Polygon to a GeoJSON Feature."""
    return {
        "type": "Feature",
        "properties": properties,
        "geometry": mapping(poly),
    }


# Core function

def compare_polygons(
    shp_polygon: Polygon,
    sam_polygon: Polygon,
) -> PolygonTriple:
    """
    Compare two Shapely polygons and return their intersection and ALL
    disjoint pieces.

    Parameters
    ----------
    shp_polygon : Shapely Polygon  (e.g. shapefile footprint)
    sam_polygon : Shapely Polygon  (e.g. SAM-detected footprint)

    Returns
    -------
    PolygonTriple with:
      .intersection — single polygon (the overlap region)
      .shp_only     — list of ALL pieces in shp but not sam
      .sam_only     — list of ALL pieces in sam but not shp
      .iou          — intersection over union score

    Example
    -------
    Two triangles partially overlapping:
      .intersection → 1 polygon  (the overlap)
      .shp_only     → 1 polygon  (leftover from triangle 1)
      .sam_only     → 1 polygon  (leftover from triangle 2)
      total disjoint pieces = 2
    """
    shp_polygon = _clean(shp_polygon)
    sam_polygon = _clean(sam_polygon)

    # Intersection — kept as single largest polygon
    intersection = _largest(shp_polygon.intersection(sam_polygon))

    # Disjoint pieces — keep ALL pieces, not just largest
    shp_only = _all_pieces(shp_polygon.difference(sam_polygon))
    sam_only = _all_pieces(sam_polygon.difference(shp_polygon))

    union_area = shp_polygon.union(sam_polygon).area
    iou = shp_polygon.intersection(sam_polygon).area / union_area if union_area > 0 else 0.0

    return PolygonTriple(
        shp_polygon  = shp_polygon,
        sam_polygon  = sam_polygon,
        intersection = intersection,
        shp_only     = shp_only,
        sam_only     = sam_only,
        iou          = iou,
    )


# Output functions

def disjoint_intersection_to_json(
    shp_polygon: Polygon,
    sam_polygon: Polygon,
) -> dict:
    """
    Returns a dict in the format:
    {
        "intersection": { GeoJSON Feature } or null,
        "disjoint": [
            { GeoJSON Feature },   ← pieces from shp_only
            { GeoJSON Feature },   ← pieces from sam_only
            ...
        ]
    }
    """
    result = compare_polygons(shp_polygon, sam_polygon)

    # Intersection feature
    intersection_feature = (
        _poly_to_feature(
            result.intersection,
            {"name": "intersection", "iou": result.iou}
        )
        if result.intersection else None
    )

    # All disjoint pieces — shp_only first, then sam_only
    disjoint_features = []
    for i, poly in enumerate(result.shp_only):
        disjoint_features.append(
            _poly_to_feature(poly, {
                "name":   "shp_only",
                "piece":  i,
                "source": "shapefile",
            })
        )
    for i, poly in enumerate(result.sam_only):
        disjoint_features.append(
            _poly_to_feature(poly, {
                "name":   "sam_only",
                "piece":  i,
                "source": "sam",
            })
        )

    return {
        "intersection": intersection_feature,
        "disjoint":     disjoint_features,
    }


############ RYAN THIS IS THE FUNCTION TO CALL FOR YOUR REQUIREMENT
def get_intersection_output_as_json(
    shp_polygon: Polygon,
    sam_polygon: Polygon,
    out_path: str = "comparison.geojson",
) -> dict:
    """
    Run to_json() and save the result to a file.
    Also returns the dict.
    """
    result = disjoint_intersection_to_json(shp_polygon, sam_polygon)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"GeoJSON saved → {out_path}")

    return result

def summary_polygon(
    shp_polygon: Polygon,
    sam_polygon: Polygon,
    out_path: str = "summary_polygon.geojson",
) -> dict:
    """
    Output a GeoJSON FeatureCollection containing all regions —
    intersection and all disjoint pieces — in a format that can be
    opened directly in QGIS.

    Each feature has a 'name', 'source', and 'iou' property so you
    can style them by category in QGIS.

    Parameters
    ----------
    shp_polygon : Shapely Polygon
    sam_polygon : Shapely Polygon
    out_path    : file path to save (default: summary_polygon.geojson)

    Returns
    -------
    GeoJSON FeatureCollection dict
    """
    result = compare_polygons(shp_polygon, sam_polygon)

    features = []

    # Intersection
    if result.intersection and not result.intersection.is_empty:
        features.append(_poly_to_feature(result.intersection, {
            "name":   "intersection",
            "source": "both",
            "iou":    round(result.iou, 4),
        }))

    # All shp_only pieces
    for i, poly in enumerate(result.shp_only):
        features.append(_poly_to_feature(poly, {
            "name":   "shp_only",
            "source": "shapefile",
            "piece":  i,
            "iou":    round(result.iou, 4),
        }))

    # All sam_only pieces
    for i, poly in enumerate(result.sam_only):
        features.append(_poly_to_feature(poly, {
            "name":   "sam_only",
            "source": "sam",
            "piece":  i,
            "iou":    round(result.iou, 4),
        }))

    feature_collection = {
        "type":     "FeatureCollection",
        "crs": {
            "type":       "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}
        },
        "features": features,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(feature_collection, f, indent=2)
    print(f"Summary GeoJSON saved → {out_path}  ({len(features)} features)")

    return feature_collection

def intersection_geojson(
    shp_polygon: Polygon,
    sam_polygon: Polygon,
    out_path: str = "intersection.geojson",
) -> dict:
    """
    Output a GeoJSON FeatureCollection containing only the intersection polygon.
    Compatible with QGIS.
    """
    result = compare_polygons(shp_polygon, sam_polygon)

    features = []
    if result.intersection and not result.intersection.is_empty:
        features.append(_poly_to_feature(result.intersection, {
            "name":   "intersection",
            "source": "both",
            "iou":    round(result.iou, 4),
        }))

    feature_collection = {
        "type": "FeatureCollection",
        "crs": {
            "type":       "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
        },
        "features": features,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(feature_collection, f, indent=2)
    print(f"Intersection GeoJSON saved → {out_path}  ({len(features)} features)")

    return feature_collection


def disjoint_geojson(
    shp_polygon: Polygon,
    sam_polygon: Polygon,
    out_path: str = "disjoint.geojson",
) -> dict:
    """
    Output a GeoJSON FeatureCollection containing only the disjoint pieces
    (all shp_only and sam_only pieces).
    Compatible with QGIS.
    """
    result = compare_polygons(shp_polygon, sam_polygon)

    features = []
    for i, poly in enumerate(result.shp_only):
        features.append(_poly_to_feature(poly, {
            "name":   "shp_only",
            "source": "shapefile",
            "piece":  i,
            "iou":    round(result.iou, 4),
        }))
    for i, poly in enumerate(result.sam_only):
        features.append(_poly_to_feature(poly, {
            "name":   "sam_only",
            "source": "sam",
            "piece":  i,
            "iou":    round(result.iou, 4),
        }))

    feature_collection = {
        "type": "FeatureCollection",
        "crs": {
            "type":       "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
        },
        "features": features,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(feature_collection, f, indent=2)
    print(f"Disjoint GeoJSON saved → {out_path}  ({len(features)} features)")

    return feature_collection