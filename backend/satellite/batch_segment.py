"""
Batch segment using LangSAM + GroundingDINO,
validated using OSM building polygons.

Usage
-----
    from batch_segment import load_model, detect_buildings

    sam = load_model()
    polygons = detect_buildings(
        image_path="satellite.png",
        bounds=(min_lon, min_lat, max_lon, max_lat),
        sam=sam,
    )

Or as a script (from geo-mirror root):
    uv run python -m backend.satellite.batch_segment \
        --image output/batch_image_sample.png \
        --bounds 140.885 36.950 140.892 36.955 \
        --output output/buildings.geojson

    uv run python -m backend.satellite.batch_segment --image output/batch_image_sample.png --bounds 140.885 36.950 140.892 36.955 --output output/buildings.geojson

    # With visualization:
    uv run python -m backend.satellite.batch_segment \
        --image output/batch_image_sample.png \
        --bounds 140.885 36.950 140.892 36.955 \
        --output output/buildings.geojson \
        --output-viz output/buildings_viz.png \
        --visualize
    
    uv run python -m backend.satellite.batch_segment --image output/batch_image_sample.png --bounds 140.885 36.950 140.892 36.955 --output output/buildings.geojson --output-viz output/buildings_viz.png --visualize

    # Convert output to lon/lat coordinates:
    uv run python -m backend.satellite.batch_segment \
        --image output/batch_image_sample.png \
        --bounds 140.885 36.950 140.892 36.955 \
        --output buildings.geojson \
        --geo
...
"""

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import osmnx as ox
import torch
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from samgeo.text_sam import LangSAM
from shapely.geometry import mapping, Polygon
from skimage import measure


# ---------------------------------------------------------------------------
# Config defaults (override via detect_buildings() kwargs)
# ---------------------------------------------------------------------------
DEFAULT_TEXT_PROMPT       = "building . rooftop . warehouse . house"
DEFAULT_BOX_THRESHOLD     = 0.225
DEFAULT_TEXT_THRESHOLD    = 0.25
DEFAULT_MAX_BOX_AREA      = 0.50
DEFAULT_OSM_OVERLAP       = 0.20
DEFAULT_MIN_POLYGON_AREA  = 100 


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_model() -> LangSAM:
    """Load and return the LangSAM model. Call once and reuse."""
    print("Loading LangSAM model...")
    sam = LangSAM()
    print("Model ready.")
    return sam


def detect_buildings(
    image_path: str | Path,
    bounds: Tuple[float, float, float, float],
    sam: LangSAM,
    *,
    text_prompt: str = DEFAULT_TEXT_PROMPT,
    box_threshold: float = DEFAULT_BOX_THRESHOLD,
    text_threshold: float = DEFAULT_TEXT_THRESHOLD,
    max_box_area_ratio: float = DEFAULT_MAX_BOX_AREA,
    osm_overlap_threshold: float = DEFAULT_OSM_OVERLAP,
    min_polygon_area_px: int = DEFAULT_MIN_POLYGON_AREA,
    visualize: bool = False,
    output_viz: str | Path | None = None,
    verbose: bool = True,
) -> List[Polygon]:
    """
    Detect buildings in a satellite PNG and return their pixel-space polygons.

    Parameters
    ----------
    image_path : path to the input satellite PNG
    bounds     : (min_lon, min_lat, max_lon, max_lat) geographic bounds of the image
    sam        : LangSAM instance from load_model()

    Keyword arguments
    -----------------
    text_prompt           : GroundingDINO text prompt
    box_threshold         : GroundingDINO box confidence threshold
    text_threshold        : GroundingDINO text confidence threshold
    max_box_area_ratio    : drop bounding boxes covering more than this fraction of the image
    osm_overlap_threshold : minimum fraction of SAM mask that must overlap OSM building footprint
    min_polygon_area_px   : discard contours smaller than this many pixels
    visualize             : if True, show + save a comparison figure
    output_viz            : path to save the visualization PNG (default: alongside image_path)
    verbose               : print progress messages

    Returns
    -------
    List of shapely Polygon objects in pixel coordinates (col, row).
    """
    image_path = Path(image_path)
    min_lon, min_lat, max_lon, max_lat = bounds
    west, south, east, north = min_lon, min_lat, max_lon, max_lat

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    # 1. Load image
    image_pil = Image.open(image_path).convert("RGB")
    img_w, img_h = image_pil.size
    img_area = img_w * img_h
    log(f"Image: {img_w}x{img_h}px  |  bounds: W={west} S={south} E={east} N={north}")

    # 2. GroundingDINO → bounding boxes
    boxes, logits, phrases = sam.predict_dino(
        image_pil, text_prompt, box_threshold, text_threshold
    )
    log(f"GroundingDINO raw detections: {len(boxes)}")

    # 3. Filter boxes by size (cleaning step)
    keep = []
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.tolist()
        ratio = ((x2 - x1) * (y2 - y1)) / img_area
        if ratio <= max_box_area_ratio:
            keep.append(i)
        else:
            log(f"  Dropped oversized box: '{phrases[i]}' area={ratio:.1%}")

    boxes   = boxes[keep]
    logits  = logits[keep]
    phrases = [phrases[i] for i in keep]
    log(f"After size filter: {len(boxes)} boxes")

    if len(boxes) == 0:
        log("No boxes survived — returning empty list.")
        return []

    # 4. SAM → masks
    masks = sam.predict_sam(image_pil, boxes)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks.squeeze(1)
    log(f"SAM masks: {masks.shape[0]}")

    # 5. OSM building footprints → pixel-space raster mask
    log("Fetching OSM building footprints...")
    try:
        buildings_osm = ox.features_from_bbox(
            bbox=(west, south, east, north),
            tags={"building": True},
        )
        buildings_osm = buildings_osm[
            buildings_osm.geometry.type.isin(["Polygon", "MultiPolygon"])
        ].copy()
        buildings_osm = buildings_osm[buildings_osm.geometry.is_valid]
        buildings_osm = buildings_osm[~buildings_osm.geometry.is_empty]
        log(f"OSM buildings found: {len(buildings_osm)}")

        geo_transform = from_bounds(west, south, east, north, img_w, img_h)
        osm_mask = rasterize(
            [(geom, 1) for geom in buildings_osm.geometry],
            out_shape=(img_h, img_w),
            transform=geo_transform,
            fill=0,
            dtype=np.uint8,
        ).astype(bool)
    except Exception as exc:
        log(f"OSM fetch failed ({exc}) — skipping OSM filter, keeping all SAM masks.")
        osm_mask = np.ones((img_h, img_w), dtype=bool)  # accept everything

    # 6. OSM overlap filter + contour extraction
    validated_polygons: List[Polygon] = []
    validated_masks_viz   = []
    validated_phrases_viz = []
    validated_logits_viz  = []

    for mask, phrase, logit in zip(masks, phrases, logits):
        m = mask.cpu().numpy().astype(bool)
        mask_pixels = m.sum()
        if mask_pixels < min_polygon_area_px:
            log(f"  Skipped tiny mask ({mask_pixels}px): '{phrase}'")
            continue

        overlap_ratio = (m & osm_mask).sum() / mask_pixels
        if overlap_ratio < osm_overlap_threshold:
            log(f"  Rejected (OSM overlap={overlap_ratio:.1%}): '{phrase}' conf={logit:.2f}")
            continue

        contours = measure.find_contours(m.astype(float), level=0.5)
        if not contours:
            continue

        largest = max(contours, key=len)
        coords = [(c[1], c[0]) for c in largest]

        if len(coords) < 3:
            continue

        poly = Polygon(coords)
        if not poly.is_valid or poly.area < min_polygon_area_px:
            continue

        validated_polygons.append(poly)
        validated_masks_viz.append(m)
        validated_phrases_viz.append(phrase)
        validated_logits_viz.append(logit)

    log(f"Final validated buildings: {len(validated_polygons)}")

    # 7. Optional visualisation
    if visualize:
        _visualize(
            image_pil,
            validated_masks_viz,
            validated_polygons,
            validated_phrases_viz,
            validated_logits_viz,
            output_path=output_viz or image_path.parent / (image_path.stem + "_buildings.png"),
        )

    return validated_polygons


def save_geojson(
    polygons: List[Polygon],
    output_path: str | Path,
    bounds: Tuple[float, float, float, float] | None = None,
    image_size: Tuple[int, int] | None = None,
) -> None:
    """
    Save detected polygons to a GeoJSON file.

    If bounds + image_size are provided, coordinates are converted from
    pixel space to geographic (lon/lat). Otherwise pixel coordinates are saved.

    Parameters
    ----------
    polygons    : output of detect_buildings()
    output_path : where to write the .geojson file
    bounds      : (min_lon, min_lat, max_lon, max_lat)
    image_size  : (width_px, height_px)
    """
    output_path = Path(output_path)

    features = []
    for i, poly in enumerate(polygons):
        if bounds is not None and image_size is not None:
            poly = _pixels_to_geo(poly, bounds, image_size)
        features.append({
            "type": "Feature",
            "id": i,
            "geometry": mapping(poly),
            "properties": {"id": i},
        })

    geojson = {"type": "FeatureCollection", "features": features}
    output_path.write_text(json.dumps(geojson, indent=2))
    print(f"Saved {len(polygons)} polygons → {output_path}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pixels_to_geo(
    poly: Polygon,
    bounds: Tuple[float, float, float, float],
    image_size: Tuple[int, int],
) -> Polygon:
    """Convert a pixel-space Polygon to geographic coordinates (lon, lat)."""
    min_lon, min_lat, max_lon, max_lat = bounds
    img_w, img_h = image_size

    def px_to_lonlat(x: float, y: float) -> Tuple[float, float]:
        lon = min_lon + (x / img_w) * (max_lon - min_lon)
        lat = max_lat - (y / img_h) * (max_lat - min_lat)
        return lon, lat

    geo_coords = [px_to_lonlat(x, y) for x, y in poly.exterior.coords]
    return Polygon(geo_coords)


def _visualize(
    image_pil: Image.Image,
    masks: list,
    polygons: List[Polygon],
    phrases: list,
    logits: list,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(f"Building detection — {len(polygons)} buildings found", fontsize=13)

    axes[0].imshow(image_pil)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(image_pil)
    axes[1].set_title(f"Detected buildings: {len(polygons)}")
    axes[1].axis("off")

    colors = plt.cm.tab20.colors

    for i, (m, poly, phrase, logit) in enumerate(zip(masks, polygons, phrases, logits)):
        color = colors[i % len(colors)]

        # filled overlay
        overlay = np.zeros((*m.shape, 4))
        overlay[m] = [*color, 0.40]
        axes[1].imshow(overlay)

        # polygon contour
        xs, ys = poly.exterior.xy
        axes[1].plot(xs, ys, linewidth=1.5, color=color)

        # centroid label
        rows, cols = np.where(m)
        if len(rows):
            axes[1].text(
                cols.mean(), rows.mean(),
                f"{phrase}\n{logit:.2f}",
                color="white", fontsize=6, ha="center", va="center",
                bbox=dict(facecolor="black", alpha=0.4, pad=1),
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
    print(f"Visualization saved → {output_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect buildings in a satellite PNG.")
    parser.add_argument("--image",   required=True, help="Path to satellite PNG")
    parser.add_argument("--bounds",  required=True, nargs=4, type=float,
                        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    parser.add_argument("--output",  default="buildings.geojson", help="Output GeoJSON path")
    parser.add_argument("--output-viz", default="output/buildings_viz.png")
    parser.add_argument("--geo",     action="store_true",
                        help="Convert polygons to lon/lat before saving")
    parser.add_argument("--visualize", action="store_true", help="Show and save visualization")
    parser.add_argument("--box-threshold",  type=float, default=DEFAULT_BOX_THRESHOLD)
    parser.add_argument("--text-threshold", type=float, default=DEFAULT_TEXT_THRESHOLD)
    parser.add_argument("--osm-overlap",    type=float, default=DEFAULT_OSM_OVERLAP)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    bounds = tuple(args.bounds)
    image_path = Path(args.image)

    sam = load_model()
    polygons = detect_buildings(
        image_path=image_path,
        bounds=bounds,
        sam=sam,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        osm_overlap_threshold=args.osm_overlap,
        visualize=args.visualize,
        output_viz=args.output_viz,
    )

    image_size = Image.open(image_path).size if args.geo else None
    save_geojson(
        polygons,
        output_path=args.output,
        bounds=bounds if args.geo else None,
        image_size=image_size,
    )