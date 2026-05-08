"""
Single-building polygon comparison using SAM (Segment Anything Model).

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
    uv run python -m backend.satellite.compare_example
    uv run python -m backend.satellite.compare_example --example destroyed
    uv run python -m backend.satellite.compare_example --building-idx 407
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
    # Outer ring: roughly 5% of bounding box diagonal outside the polygon
    diag = np.sqrt((polygon.bounds[2]-polygon.bounds[0])**2 +
                   (polygon.bounds[3]-polygon.bounds[1])**2)
    outer = polygon.buffer(diag * 0.06)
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


# SAM inference.

def _load_sam(model_id: str):
    import torch
    from transformers import SamModel, SamProcessor
    device = (
        "mps"  if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available()          else
        "cpu"
    )
    print(f"  Loading SAM ({model_id})  device={device}...")
    processor = SamProcessor.from_pretrained(model_id)
    model     = SamModel.from_pretrained(model_id).to(device)
    model.eval()
    return model, processor, device


def run_sam(
    image: Image.Image,
    pos_pts_px: list[tuple[float, float]],   # positive points (inside building)
    neg_pts_px: list[tuple[float, float]],   # negative points (outside building)
    model,
    processor,
    device: str,
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Run SAM with multiple positive + negative point prompts.

    SAM input shapes (HuggingFace):
      input_points: (batch, point_batch, num_points, 2)
      input_labels: (batch, point_batch, num_points)
        label 1 = foreground / positive
        label 0 = background / negative

    Returns:
        mask:   Binary uint8 mask (H×W).
        scores: SAM's predicted IoU scores for each candidate mask.
    """
    import torch

    all_pts    = pos_pts_px + neg_pts_px
    all_labels = [1] * len(pos_pts_px) + [0] * len(neg_pts_px)

    # Shape: [batch=1][point_batch=1][num_points][2]
    input_points = [[ [list(p) for p in all_pts] ]]
    input_labels = [[ all_labels ]]

    inputs = processor(
        images=image,
        input_points=input_points,
        input_labels=input_labels,
        return_tensors="pt",
    )
    # MPS does not support float64
    inputs = {
        k: v.to(torch.float32).to(device) if v.dtype == torch.float64
        else v.to(device)
        for k, v in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )
    scores = outputs.iou_scores[0, 0].cpu().numpy()
    best   = int(np.argmax(scores))
    mask   = masks[0][0, best].numpy().astype(np.uint8) * 255
    print(f"  SAM scores: {[f'{s:.3f}' for s in scores]}  → mask {best}")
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


# Main.

def run(
    building_idx: int = 824,
    output: str | None = None,
    sam_model: str = "facebook/sam-vit-base",
    n_pos: int = 6,
    n_neg: int = 4,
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
    neg_geo = _sample_exterior_points(shp_poly, n=n_neg)

    pos_px = [lonlat_to_px(lon, lat) for lon, lat in pos_geo]
    neg_px = [lonlat_to_px(lon, lat) for lon, lat in neg_geo]

    print(f"  Prompts: {len(pos_px)} positive (interior) + {len(neg_px)} negative (exterior)")

    # 4. Run SAM.
    print(f"\nRunning SAM ({sam_model})...")
    sam_obj, sam_proc, device = _load_sam(sam_model)
    mask, scores = run_sam(img, pos_px, neg_px,
                           model=sam_obj, processor=sam_proc, device=device)
    best_score = float(np.max(scores))

    # 5. Mask → polygon → IoU.
    sam_poly_full = _mask_to_polygon(mask)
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

    print(f"\n{'─'*52}")
    print(f"Building : {row.get('建物ID','?')}")
    print(f"Shapefile: {shp_area:.0f} m²   {len(shp_px)-1} vertices")
    print(f"SAM      : {sam_area:.0f} m²   score={best_score:.3f}")
    print(f"IoU      : {iou:.3f}")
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

    out_path = output or str(_ROOT / "backend/satellite/polygon_comparison.png")
    canvas.save(out_path)
    print(f"\nSaved → {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM building polygon comparison")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--example", choices=list(EXAMPLES.keys()),
                     help=f"Named example ({', '.join(EXAMPLES)})")
    grp.add_argument("--building-idx", type=int,
                     help="GeoDataFrame row index of the building")
    parser.add_argument("--sam-model", default="facebook/sam-vit-base")
    parser.add_argument("--n-pos", type=int, default=6,
                        help="Number of positive prompt points (default 6)")
    parser.add_argument("--n-neg", type=int, default=4,
                        help="Number of negative prompt points (default 4)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.example:
        idx, desc = EXAMPLES[args.example]
        print(f"Example '{args.example}': {desc}")
    else:
        idx = args.building_idx if args.building_idx is not None else 824

    run(building_idx=idx, output=args.out, sam_model=args.sam_model,
        n_pos=args.n_pos, n_neg=args.n_neg)


if __name__ == "__main__":
    main()
