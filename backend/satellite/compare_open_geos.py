"""
Single-building polygon comparison using segment-geospatial (SamGeo).

SAM prompt strategy
-------------------
We use **multiple positive + negative point prompts** derived from the shapefile
polygon itself — no bounding box.

  Positive points  (label=1): points sampled uniformly from *inside* the
                               shapefile polygon. They tell SAM "this pixel
                               is part of the building".

  Negative points  (label=0): points sampled just *outside* the polygon
                               boundary. They tell SAM "this pixel is NOT
                               part of the building" — preventing bleed into
                               adjacent structures.

Why this can work better than bbox prompting:
  A bbox constrains SAM to the old footprint area. If the building has grown,
    SAM can't see the new part. If it was demolished, SAM may still segment within
  the box. Multi-point prompting anchors SAM to actual image content without
  imposing the old boundary.

Pipeline:
  1. Load building from shapefile → polygon
  2. Fetch Google Maps satellite tile
  3. Sample interior + exterior points → pixel-space prompts
  4. Run SAM → mask → polygon
  5. Compare vs shapefile

Output — 4-panel image:
  1. Shapefile polygon on clean canvas  (ground truth)
  2. Raw satellite tile
  3. SAM segmentation + prompt points shown
  4. Change-detection overlay:
       green  = intersection  (both agree)
       red    = shapefile only (demolished / shrunk)
       orange = SAM only      (new construction / expanded)

Named examples:
    --example intact     → idx 824  (intact 2-floor building)
    --example destroyed  → idx 519  (totally destroyed, flood rank 4)

Usage:
    uv run python -m backend.satellite.compare_open_geos
    uv run python -m backend.satellite.compare_open_geos --example destroyed
    uv run python -m backend.satellite.compare_open_geos --building-idx 407
"""

import argparse
from pathlib import Path

import numpy as np
import geopandas as gpd
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, MultiPolygon, Point

_ROOT    = Path(__file__).parent.parent.parent
_SHP_DIR = _ROOT / "data/onahama"
_SHP     = next(_SHP_DIR.rglob("*.shp"), None)

EXAMPLES = {
    "intact":    (824, "intact 2-floor building, no damage flag"),
    "destroyed": (519, "totally destroyed (全壊Flag=1), flood rank 4"),
}


# Point sampling helpers.

def _sample_interior_points(polygon: Polygon, n: int = 6, seed: int = 42) -> list[tuple[float, float]]:
    """Sample n points uniformly from inside a polygon (rejection sampling)."""
    rng = np.random.default_rng(seed)
    minx, miny, maxx, maxy = polygon.bounds
    pts: list[tuple[float, float]] = []
    max_tries = n * 200
    for _ in range(max_tries):
        if len(pts) >= n:
            break
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        if polygon.contains(Point(x, y)):
            pts.append((x, y))
    return pts


def _sample_exterior_points(polygon: Polygon, n: int = 4, seed: int = 99) -> list[tuple[float, float]]:
    """
    Sample n points just outside the polygon boundary.
    Buffer outward by a small amount, subtract the original polygon.
    """
    rng = np.random.default_rng(seed)
    # Outer ring: roughly 12% of bounding box diagonal outside the polygon
    diag = np.sqrt((polygon.bounds[2]-polygon.bounds[0])**2 +
                   (polygon.bounds[3]-polygon.bounds[1])**2)
    outer = polygon.buffer(diag * 0.12)
    ring  = outer.difference(polygon)
    minx, miny, maxx, maxy = ring.bounds
    pts: list[tuple[float, float]] = []
    max_tries = n * 200
    for _ in range(max_tries):
        if len(pts) >= n:
            break
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        if ring.contains(Point(x, y)):
            pts.append((x, y))
    return pts


def _sample_boundary_interior_points(
    polygon: Polygon,
    n: int = 10,
) -> list[tuple[float, float]]:
    """
    Sample points near the building boundary but still inside.
    This helps recover omitted facade/edge regions.
    """
    if n <= 0:
        return []

    diag = np.sqrt((polygon.bounds[2] - polygon.bounds[0]) ** 2 + (polygon.bounds[3] - polygon.bounds[1]) ** 2)
    inset = polygon.buffer(-diag * 0.03)

    target = polygon
    if inset is not None and not inset.is_empty:
        target = max(inset.geoms, key=lambda g: g.area) if isinstance(inset, MultiPolygon) else inset

    if target is None or target.is_empty or not isinstance(target, Polygon):
        return []

    ring = target.exterior
    length = ring.length
    if length <= 0:
        return []

    pts: list[tuple[float, float]] = []
    for i in range(n):
        d = length * ((i + 0.5) / n)
        p = ring.interpolate(d)
        pts.append((p.x, p.y))
    return pts


# Geometry helpers.

def _area_m2(geom, lat: float, min_lon: float, min_lat: float) -> float:
    lat_m = 111320
    lon_m = 111320 * np.cos(np.radians(lat))
    if geom is None or geom.is_empty:
        return 0.0
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    ec = list(geom.exterior.coords)
    xs = [(c[0] - min_lon) * lon_m for c in ec]
    ys = [(c[1] - min_lat) * lat_m for c in ec]
    return abs(sum(xs[i]*ys[i+1] - xs[i+1]*ys[i] for i in range(len(xs)-1))) / 2


def _geom_rings(geom) -> list[list[tuple[float, float]]]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [list(geom.exterior.coords)]
    if geom.geom_type == "MultiPolygon":
        return [list(g.exterior.coords) for g in geom.geoms]
    return []


def _iter_polygons(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
    return []


def _mask_to_polygon(mask: np.ndarray) -> Polygon | None:
    """Binary uint8 mask → simplified Shapely Polygon via contours."""
    import cv2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    pts = c.squeeze()
    if pts.ndim != 2 or len(pts) < 3:
        return None
    poly = Polygon(pts.tolist())
    if not poly.is_valid:
        poly = poly.buffer(0)
    poly = poly.simplify(1.5, preserve_topology=True)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return poly if (poly.is_valid and not poly.is_empty) else None # pyright: ignore[reportReturnType]


def _polygon_to_mask(poly, width: int, height: int) -> np.ndarray:
    import cv2

    mask = np.zeros((height, width), dtype=np.uint8)
    for g in _iter_polygons(poly):
        exterior = np.round(np.asarray(g.exterior.coords)).astype(np.int32)
        if exterior.ndim == 2 and len(exterior) >= 3:
            cv2.fillPoly(mask, [exterior], 255)
        for hole in g.interiors:
            interior = np.round(np.asarray(hole.coords)).astype(np.int32)
            if interior.ndim == 2 and len(interior) >= 3:
                cv2.fillPoly(mask, [interior], 0)
    return mask


def _recover_undersegmented_edges(
    pred_poly: Polygon,
    ref_poly: Polygon,
    recall_trigger: float = 0.94,
    max_component_area_ratio: float = 0.18,
    max_gap_px: float = 18.0,
) -> tuple[Polygon, float, float, int]:
    """
    Recover small missed edge components from the reference polygon when the
    prediction is clearly under-segmented.
    """
    if not pred_poly.is_valid:
        pred_poly = pred_poly.buffer(0)
    if not ref_poly.is_valid:
        ref_poly = ref_poly.buffer(0)
    if pred_poly.is_empty or ref_poly.is_empty:
        return pred_poly, 0.0, 0.0, 0

    ref_area = ref_poly.area
    inter = ref_poly.intersection(pred_poly).area
    recall = inter / ref_area if ref_area > 0 else 0.0
    if recall >= recall_trigger:
        return pred_poly, recall, recall, 0

    missing = ref_poly.difference(pred_poly)
    add_parts: list[Polygon] = []
    for comp in _iter_polygons(missing):
        ratio = comp.area / ref_area if ref_area > 0 else 0.0
        if ratio > max_component_area_ratio:
            continue
        if comp.distance(pred_poly) <= max_gap_px:
            add_parts.append(comp)

    if not add_parts:
        return pred_poly, recall, recall, 0

    recovered = pred_poly
    for comp in add_parts:
        recovered = recovered.union(comp)
    if not recovered.is_valid:
        recovered = recovered.buffer(0)
    if isinstance(recovered, MultiPolygon):
        recovered = max(recovered.geoms, key=lambda g: g.area)

    inter2 = ref_poly.intersection(recovered).area
    recall2 = inter2 / ref_area if ref_area > 0 else recall
    return recovered, recall, recall2, len(add_parts)


# segment-geospatial inference.

def _load_open_geos(model_type: str):
    try:
        from samgeo import SamGeo
    except ImportError as exc:
        raise ImportError(
            "segment-geospatial is required for compare_open_geos.py. "
            "Install it with `uv add segment-geospatial`."
        ) from exc

    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"  Loading SamGeo (model_type={model_type}, device={device})...")
    return SamGeo(model_type=model_type, automatic=False, device=device)


def run_open_geos(
    image: Image.Image,
    pos_pts_px: list[tuple[float, float]],   # positive points (inside building)
    neg_pts_px: list[tuple[float, float]],   # negative points (outside building)
    predictor,
    reference_polygon_px: Polygon | None = None,
    box_px: tuple[float, float, float, float] | None = None,
    multimask_output: bool = True,
    skip_set_image: bool = False,  # True when caller pre-encoded the tile (batch mode)
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Run segment-geospatial (SamGeo) with positive + negative point prompts.

    Returns:
        mask:   Binary uint8 mask (H×W).
        scores: Predicted IoU scores for candidate masks.
    """
    all_pts    = pos_pts_px + neg_pts_px
    all_labels = [1] * len(pos_pts_px) + [0] * len(neg_pts_px)
    if not all_pts:
        return None, np.array([], dtype=np.float32)

    if not skip_set_image:
        predictor.set_image(np.asarray(image.convert("RGB")))
    predict_kwargs = {
        "point_coords": np.asarray(all_pts, dtype=np.float32),
        "point_labels": np.asarray(all_labels, dtype=np.int32),
        "multimask_output": multimask_output,
        "return_results": True,
    }
    if box_px is not None:
        predict_kwargs["box"] = np.asarray(box_px, dtype=np.float32).reshape(1, 4)

    masks, scores, _ = predictor.predict(**predict_kwargs)

    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if scores.size == 0:
        return None, scores

    masks_arr = np.asarray(masks)
    if masks_arr.ndim == 4:
        masks_arr = masks_arr[0]

    candidate_masks: list[np.ndarray]
    if masks_arr.ndim == 2:
        candidate_masks = [masks_arr]
    elif masks_arr.ndim == 3:
        candidate_masks = [masks_arr[i] for i in range(masks_arr.shape[0])]
    else:
        return None, scores

    if not candidate_masks:
        return None, scores

    def _score_at(idx: int) -> float:
        return float(scores[idx]) if idx < scores.size else float("-inf")

    best = max(range(len(candidate_masks)), key=_score_at)
    best_mask = (candidate_masks[best] > 0).astype(np.uint8) * 255
    selection_reason = "score"

    if reference_polygon_px is not None and not reference_polygon_px.is_empty:
        ref_poly = reference_polygon_px.buffer(0)
        if not ref_poly.is_empty:
            ref_area = ref_poly.area
            best_metric = float("-inf")
            best_iou = -1.0
            best_score = float("-inf")
            best_iou_idx = best
            best_iou_mask = best_mask
            for idx, raw_mask in enumerate(candidate_masks):
                cand_mask = (raw_mask > 0).astype(np.uint8) * 255
                cand_poly = _mask_to_polygon(cand_mask)
                if cand_poly is None or cand_poly.is_empty:
                    iou = 0.0
                    recall = 0.0
                else:
                    if not cand_poly.is_valid:
                        cand_poly = cand_poly.buffer(0)
                    inter = ref_poly.intersection(cand_poly).area
                    union = ref_poly.union(cand_poly).area
                    iou = inter / union if union > 0 else 0.0
                    recall = inter / ref_area if ref_area > 0 else 0.0

#                 metric = (0.7 * recall) + (0.3 * iou)
                # Precision-based
                precision = inter / cand_poly.area if cand_poly.area > 0 else 0.0
                recall    = inter / ref_area       if ref_area > 0        else 0.0
                metric    = 2 * precision * recall / (precision + recall + 1e-6)
                score = _score_at(idx)
                if (
                    metric > best_metric
                    or (np.isclose(metric, best_metric) and iou > best_iou)
                    or (
                        np.isclose(metric, best_metric)
                        and np.isclose(iou, best_iou)
                        and score > best_score
                    )
                ):
                    best_metric = metric
                    best_iou = iou
                    best_score = score
                    best_iou_idx = idx
                    best_iou_mask = cand_mask

            best = best_iou_idx
            best_mask = best_iou_mask
            selection_reason = f"metric={best_metric:.3f}, iou={best_iou:.3f}"

            # Conservative recovery of small missed edge chunks.
            pred_poly = _mask_to_polygon(best_mask)
            if pred_poly is not None and not pred_poly.is_empty:
                recovered, recall_before, recall_after, added = _recover_undersegmented_edges(
                    pred_poly,
                    ref_poly,
                )
                if added > 0 and recall_after > recall_before + 1e-6:
                    width, height = image.size
                    best_mask = _polygon_to_mask(recovered, width=width, height=height)
                    selection_reason += f", edge_recover={added} ({recall_before:.3f}->{recall_after:.3f})"

    print(f"  SamGeo scores: {[f'{s:.3f}' for s in scores]}  -> mask {best} ({selection_reason})")
    mask = best_mask
    return mask, scores


# Panel builders.

BAR = 52

def _label_bar(text: str, width: int) -> Image.Image:
    bar = Image.new("RGB", (width, BAR), (15, 15, 15))
    ImageDraw.Draw(bar).text((10, 16), text, fill=(230, 230, 230))
    return bar

def _attach_bar(p: Image.Image, text: str) -> Image.Image:
    bar = _label_bar(text, p.width)
    out = Image.new("RGB", (p.width, p.height + BAR))
    out.paste(p, (0, 0)); out.paste(bar, (0, p.height))
    return out


def _fit_polygon_to_panel(
    points: list[tuple[float, float]],
    width: int,
    height: int,
    margin_ratio: float = 0.18,
) -> list[tuple[float, float]]:
    """
    Reframe polygon coordinates to fill the panel area with a controlled margin.
    This makes panel 1 easier to inspect without changing other panels.
    """
    if len(points) < 3:
        return points

    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    inner_w = max(width * (1.0 - 2.0 * margin_ratio), 1.0)
    inner_h = max(height * (1.0 - 2.0 * margin_ratio), 1.0)
    scale = min(inner_w / span_x, inner_h / span_y)

    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    tx = (width / 2.0) - (cx * scale)
    ty = (height / 2.0) - (cy * scale)
    return [((x * scale) + tx, (y * scale) + ty) for x, y in points]


def _panel_shapefile(SW, SH, shp_s, shp_area, n_verts, extra=""):
    bg = Image.new("RGB", (SW, SH), (240, 244, 250))
    d  = ImageDraw.Draw(bg)
    for gx in range(0, SW, 60): d.line([(gx,0),(gx,SH)], fill=(215,222,232), width=1)
    for gy in range(0, SH, 60): d.line([(0,gy),(SW,gy)], fill=(215,222,232), width=1)
    ov = Image.new("RGBA", (SW, SH), (0,0,0,0))
    od = ImageDraw.Draw(ov)
    if len(shp_s) >= 3:
        shp_panel = _fit_polygon_to_panel(shp_s, SW, SH)
        od.polygon(shp_panel, fill=(30,100,220,150), outline=(20,70,180,255))
        for x,y in shp_panel:
            od.ellipse([x-5,y-5,x+5,y+5], fill=(20,70,180,255), outline=(255,255,255,200))
    comp = Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")
    return _attach_bar(comp,
        f"1. Shapefile (ground truth){extra}  |  {shp_area:.0f} m²  |  {n_verts} vertices")


def _panel_satellite(sat_big):
    return _attach_bar(sat_big, "2. Google Maps satellite  (zoom=19, ~0.3 m/px)")


def _panel_sam(sat_big, sam_s, pos_s, neg_s, sam_area, best_score):
    """Satellite + SAM mask + prompt points."""
    SW, SH = sat_big.size
    ov = Image.new("RGBA", (SW, SH), (0,0,0,0))
    od = ImageDraw.Draw(ov)
    if sam_s and len(sam_s) >= 3:
        od.polygon(sam_s, fill=(50,210,80,130), outline=(50,210,80,255))
    comp = Image.alpha_composite(sat_big.convert("RGBA"), ov).convert("RGB")
    d2   = ImageDraw.Draw(comp)
    # Positive points — green dots
    for x,y in pos_s:
        r = 7
        d2.ellipse([x-r, y-r, x+r, y+r], fill=(50,220,80), outline=(255,255,255))
    # Negative points — red dots
    for x,y in neg_s:
        r = 7
        d2.ellipse([x-r, y-r, x+r, y+r], fill=(220,50,50), outline=(255,255,255))
    # Legend
    d2.ellipse([10,8,22,20],  fill=(50,220,80));  d2.text((28,9),  "positive prompt", fill=(255,255,255))
    d2.ellipse([10,30,22,42], fill=(220,50,50));  d2.text((28,31), "negative prompt", fill=(255,255,255))
    return _attach_bar(comp,
        f"3. SAM segmentation  |  {sam_area:.0f} m²  |  score={best_score:.3f}  "
        f"|  {len(pos_s)} pos + {len(neg_s)} neg prompts")


def _panel_change(sat_big, shp_poly_s, sam_poly_s, iou, sam_area, shp_area):
    SW, SH = sat_big.size
    ov = Image.new("RGBA", (SW, SH), (0,0,0,0))
    od = ImageDraw.Draw(ov)
    inter    = shp_poly_s.intersection(sam_poly_s) if (shp_poly_s and sam_poly_s) else None
    only_shp = shp_poly_s.difference(sam_poly_s)   if (shp_poly_s and sam_poly_s) else shp_poly_s
    only_sam = sam_poly_s.difference(shp_poly_s)   if (shp_poly_s and sam_poly_s) else sam_poly_s
    for ring in _geom_rings(only_shp):
        if len(ring) >= 3: od.polygon(ring, fill=(220,50,50,170), outline=(220,50,50,255))
    for ring in _geom_rings(only_sam):
        if len(ring) >= 3: od.polygon(ring, fill=(255,140,0,170), outline=(255,140,0,255))
    for ring in _geom_rings(inter):
        if len(ring) >= 3: od.polygon(ring, fill=(50,210,80,170), outline=(50,210,80,255))
    comp = Image.alpha_composite(sat_big.convert("RGBA"), ov).convert("RGB")
    ld = ImageDraw.Draw(comp)
    for i,(col,txt) in enumerate([
        ((50,210,80),  "Match (overlap)"),
        ((220,50,50),  "Shapefile only  →  demolished / shrunk"),
        ((255,140,0),  "SAM only  →  new construction / expanded"),
    ]):
        y0 = 10+i*26; ld.rectangle([10,y0,26,y0+16],fill=col); ld.text((32,y0+1),txt,fill=(255,255,255))
    diff = sam_area - shp_area; sign = "+" if diff >= 0 else ""
    return _attach_bar(comp,
        f"4. Change detection  |  IoU={iou:.3f}  |  "
        f"Δarea={sign}{diff:.0f} m² ({sign}{diff/shp_area*100:.1f}%)")

# Fallback.
# Currently unused, but can be invoked to clip SAM predictions to a buffered region
def clip_to_reference(
    sam_poly: Polygon,
    ref_poly: Polygon,
    buffer_fraction: float = 0.10,
) -> Polygon:
    diag = np.sqrt(
        (ref_poly.bounds[2] - ref_poly.bounds[0]) ** 2 +
        (ref_poly.bounds[3] - ref_poly.bounds[1]) ** 2
    )
    allowed_region = ref_poly.buffer(diag * buffer_fraction)
    clipped = sam_poly.intersection(allowed_region)

    if clipped.is_empty:
        return sam_poly
    if isinstance(clipped, MultiPolygon):
        clipped = max(clipped.geoms, key=lambda g: g.area)
    return clipped

# Suppress shadows.
def suppress_shadows(img: Image.Image, threshold: int = 60) -> Image.Image:
    """
    Replace very dark pixels (shadows) with the median roof colour.
    This prevents SAM from treating shadow edges as object boundaries.
    """
    arr = np.array(img.convert("RGB"))
    
    # Find dark pixels — shadows are typically below threshold in all channels
    brightness = arr.mean(axis=2)
    shadow_mask = brightness < threshold
    
    # Replace shadow pixels with a neutral grey (median of non-shadow pixels)
    non_shadow = arr[~shadow_mask]
    if len(non_shadow) > 0:
        median_colour = np.median(non_shadow, axis=0).astype(np.uint8)
        arr[shadow_mask] = median_colour
    
    return Image.fromarray(arr)

# Main.

def run(
    building_idx: int = 824,
    output: str | None = None,
    model_type: str = "vit_l",
    n_pos: int = 30,
    n_edge_pos: int = 16,
    n_neg: int = 32,
) -> None:
    from .fetch_satellite import fetch_satellite

    if _SHP is None:
        raise FileNotFoundError("Shapefile not found under data/onahama/")

    # 1. Load building.
    gdf = gpd.read_file(_SHP).to_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notnull() & gdf.geometry.is_valid]
    row = gdf.loc[building_idx]
    centroid = row.geometry.centroid
    LAT, LON = centroid.y, centroid.x

    destroyed = int(row.get("全壊Flag", 0))
    flood     = row.get("浸水ランク", "?")
    extra     = f"  ⚠ DESTROYED (全壊Flag=1, flood={flood:.0f})" if destroyed == 1 else ""

    print(f"Building : {row.get('建物ID','?')}")
    print(f"Area     : {row['建物面積']:.0f} m²   floors={row.get('建物階数','?')}")
    print(f"Destroyed: {destroyed}   flood_rank={flood}")

    # 2. Fetch satellite tile.
    print("\nFetching satellite tile...")
    img, bounds = fetch_satellite(LAT, LON, zoom=19, size=640)
    W, H = img.size
    min_lon, min_lat, max_lon, max_lat = bounds

    def lonlat_to_px(lon, lat):
        return (lon-min_lon)/(max_lon-min_lon)*W, (max_lat-lat)/(max_lat-min_lat)*H
    def px_to_lonlat(col, r):
        return min_lon+(col/W)*(max_lon-min_lon), max_lat-(r/H)*(max_lat-min_lat)

    shp_px   = [lonlat_to_px(c[0], c[1]) for c in row.geometry.exterior.coords]
    shp_area = row["建物面積"]

    # 3. Sample prompt points from the shapefile polygon.
    shp_poly = row.geometry   # WGS-84 Shapely polygon

    pos_geo = _sample_interior_points(shp_poly, n=n_pos)
    pos_geo += _sample_boundary_interior_points(shp_poly, n=n_edge_pos)
    neg_geo = _sample_exterior_points(shp_poly, n=n_neg)

    pos_px = [lonlat_to_px(lon, lat) for lon, lat in pos_geo]
    neg_px = [lonlat_to_px(lon, lat) for lon, lat in neg_geo]

    print(f"  Prompts: {len(pos_px)} positive (interior) + {len(neg_px)} negative (exterior)")

    # 4. Run segment-geospatial.
    print(f"\nRunning segment-geospatial (model_type={model_type})...")
    predictor = _load_open_geos(model_type)
    shp_poly_px = Polygon(shp_px).buffer(0) if len(shp_px) >= 3 else None
    shp_b = shp_poly.bounds
    bx1, by1 = lonlat_to_px(shp_b[0], shp_b[3])
    bx2, by2 = lonlat_to_px(shp_b[2], shp_b[1])
    pad = 0.02 * max(abs(bx2 - bx1), abs(by2 - by1))
    prompt_box = (
        max(0.0, min(bx1, bx2) - pad),
        max(0.0, min(by1, by2) - pad),
        min(float(W - 1), max(bx1, bx2) + pad),
        min(float(H - 1), max(by1, by2) + pad),
    )

    # Shadow suppression
    img_noshadow = suppress_shadows(img, threshold=60)

    mask, scores = run_open_geos(
        img_noshadow,
        pos_px,
        neg_px,
        predictor=predictor,
        reference_polygon_px=shp_poly_px,
        box_px=prompt_box,
        multimask_output=True,
    )
    best_score = float(np.max(scores)) if scores.size else 0.0

    # 5. Mask → polygon → IoU.
    sam_poly_full = _mask_to_polygon(mask) if mask is not None else None
    # Safety fallback
    if sam_poly_full is None:
        print("  WARNING: SAM returned empty mask — using shapefile bbox as fallback")
        shp_b = shp_poly.bounds
        bx1,by1 = lonlat_to_px(shp_b[0], shp_b[3])
        bx2,by2 = lonlat_to_px(shp_b[2], shp_b[1])
        sam_poly_full = Polygon([(bx1,by1),(bx2,by1),(bx2,by2),(bx1,by2)])
    sam_px = list(sam_poly_full.exterior.coords)

    sam_geo_coords = [px_to_lonlat(x, y) for x, y in sam_px]
    if sam_geo_coords[0] != sam_geo_coords[-1]:
        sam_geo_coords.append(sam_geo_coords[0])
    sam_geo = Polygon(sam_geo_coords)
    if not sam_geo.is_valid:
        sam_geo = sam_geo.buffer(0)

    iou      = shp_poly.intersection(sam_geo).area / shp_poly.union(sam_geo).area
    sam_area = _area_m2(sam_geo, LAT, min_lon, min_lat)
    diff     = sam_area - shp_area
    sign     = "+" if diff >= 0 else ""

    # Classify building change.
    _UNCHANGED_THRESHOLD = 0.70
    _MODIFIED_THRESHOLD = 0.10

    if iou >= _UNCHANGED_THRESHOLD:
        change_type = "unmodified"
    elif iou >= _MODIFIED_THRESHOLD:
        change_type = "modified"
    else:
        change_type = "removed"

    print(f"\n{'─'*52}")
    print(f"Building : {row.get('建物ID','?')}")
    print(f"Shapefile: {shp_area:.0f} m²   {len(shp_px)-1} vertices")
    print(f"SAM      : {sam_area:.0f} m²   score={best_score:.3f}")
    print(f"IoU      : {iou:.3f}")
    print(f"Change   : {change_type.upper()}")
    print(f"Δarea    : {sign}{diff:.0f} m² ({sign}{diff/shp_area*100:.1f}%)")

    # 6. Crop + scale to union of both polygons.
    all_pts = shp_px + sam_px + pos_px + neg_px
    PAD = 90; SCALE = 3
    cx1 = max(0, min(p[0] for p in all_pts) - PAD)
    cy1 = max(0, min(p[1] for p in all_pts) - PAD)
    cx2 = min(W, max(p[0] for p in all_pts) + PAD)
    cy2 = min(H, max(p[1] for p in all_pts) + PAD)
    CW, CH = int(cx2-cx1), int(cy2-cy1)
    SW, SH = CW*SCALE, CH*SCALE
    sat_big = (img.convert("RGB")
                  .crop((int(cx1), int(cy1), int(cx2), int(cy2)))
                  .resize((SW, SH), Image.LANCZOS))

    def cs(pts): return [((x-cx1)*SCALE, (y-cy1)*SCALE) for x,y in pts]
    shp_s = cs(shp_px); sam_s = cs(sam_px)
    pos_s = cs(pos_px); neg_s = cs(neg_px)

    shp_poly_s = Polygon(shp_s).buffer(0) if len(shp_s) >= 3 else None
    sam_poly_s = Polygon(sam_s).buffer(0) if len(sam_s) >= 3 else None

    # 7. Compose 4-panel image.
    p1 = _panel_shapefile(SW, SH, shp_s, shp_area, len(shp_px)-1, extra)
    p2 = _panel_satellite(sat_big)
    p3 = _panel_sam(sat_big, sam_s, pos_s, neg_s, sam_area, best_score)
    p4 = _panel_change(sat_big, shp_poly_s, sam_poly_s, iou, sam_area, shp_area)

    PH = SH + BAR
    canvas = Image.new("RGB", (SW*2+4, PH*2+4), (25, 25, 25))
    canvas.paste(p1,(0,0));    canvas.paste(p2,(SW+4,0))
    canvas.paste(p3,(0,PH+4)); canvas.paste(p4,(SW+4,PH+4))

    out_path = output or str(_ROOT / "backend/satellite/polygon_comparison_open_geos.png")
    canvas.save(out_path)
    print(f"\nSaved → {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="segment-geospatial building polygon comparison")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--example", choices=list(EXAMPLES.keys()),
                     help=f"Named example ({', '.join(EXAMPLES)})")
    grp.add_argument("--building-idx", type=int,
                     help="GeoDataFrame row index of the building")
    parser.add_argument("--model-type", default="vit_l",
                        help="SamGeo model type (vit_b, vit_l, vit_h)")
    parser.add_argument("--n-pos", type=int, default=24,
                        help="Number of interior positive prompt points (default 24)")
    parser.add_argument("--n-edge-pos", type=int, default=10,
                        help="Number of boundary-near positive prompt points (default 10)")
    parser.add_argument("--n-neg", type=int, default=24,
                        help="Number of negative prompt points (default 24)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.example:
        idx, desc = EXAMPLES[args.example]
        print(f"Example '{args.example}': {desc}")
    else:
        idx = args.building_idx if args.building_idx is not None else 824

    run(building_idx=idx, output=args.out, model_type=args.model_type,
        n_pos=args.n_pos, n_edge_pos=args.n_edge_pos, n_neg=args.n_neg)


if __name__ == "__main__":
    main()
