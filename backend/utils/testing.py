import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon

import backend.satellite.compare_open_geos as geo
from .polygon_intersection import (
    PolygonTriple,
    _largest,
    disjoint_geojson,
    intersection_geojson,
    output_polygon_as_geojson,
    summary_polygon,
)

_ROOT = Path(__file__).parent.parent.parent
_SHP_DIR = _ROOT / "data/onahama"
_SHP = next(_SHP_DIR.rglob("*.shp"), None)

EXAMPLES = {
    "intact": (824, "intact 2-floor building, no damage flag"),
    "destroyed": (519, "totally destroyed (全壊Flag=1), flood rank 4"),
}


def run(
    building_idx: int = 519,
    output: str | None = None,
    model_type: str = "vit_l",
    n_pos: int = 6,
    n_neg: int = 4,
) -> tuple[Polygon, Polygon]:
    from backend.satellite.fetch_satellite import fetch_satellite

    if _SHP is None:
        raise FileNotFoundError("Shapefile not found under data/onahama/")

    # 1) Load selected building.
    gdf = gpd.read_file(_SHP).to_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notnull() & gdf.geometry.is_valid]
    row = gdf.loc[building_idx]
    centroid = row.geometry.centroid
    lat, lon = centroid.y, centroid.x

    destroyed = int(row.get("全壊Flag", 0))
    flood = row.get("浸水ランク", "?")

    print(f"Building : {row.get('建物ID', '?')}")
    print(f"Area     : {row['建物面積']:.0f} m²   floors={row.get('建物階数', '?')}")
    print(f"Destroyed: {destroyed}   flood_rank={flood}")

    # 2) Fetch satellite tile.
    print("\nFetching satellite tile...")
    img, bounds = fetch_satellite(lat, lon, zoom=19, size=640)
    width, height = img.size
    min_lon, min_lat, max_lon, max_lat = bounds

    def lonlat_to_px(lon_value, lat_value):
        x = (lon_value - min_lon) / (max_lon - min_lon) * width
        y = (max_lat - lat_value) / (max_lat - min_lat) * height
        return x, y

    def px_to_lonlat(x, y):
        lon_value = min_lon + (x / width) * (max_lon - min_lon)
        lat_value = max_lat - (y / height) * (max_lat - min_lat)
        return lon_value, lat_value

    shp_poly = row.geometry
    shp_px = [lonlat_to_px(coord[0], coord[1]) for coord in shp_poly.exterior.coords]
    shp_area = row["建物面積"]

    # 3) Sample prompt points from shapefile geometry.
    pos_geo = geo._sample_interior_points(shp_poly, n=n_pos)
    neg_geo = geo._sample_exterior_points(shp_poly, n=n_neg)
    pos_px = [lonlat_to_px(lon_value, lat_value) for lon_value, lat_value in pos_geo]
    neg_px = [lonlat_to_px(lon_value, lat_value) for lon_value, lat_value in neg_geo]

    print(f"  Prompts: {len(pos_px)} positive (interior) + {len(neg_px)} negative (exterior)")

    # 4) Run segment-geospatial.
    print(f"\nRunning segment-geospatial (model_type={model_type})...")
    predictor = geo._load_open_geos(model_type)
    shp_poly_px = Polygon(shp_px).buffer(0) if len(shp_px) >= 3 else None
    shp_bounds = shp_poly.bounds
    bx1, by1 = lonlat_to_px(shp_bounds[0], shp_bounds[3])
    bx2, by2 = lonlat_to_px(shp_bounds[2], shp_bounds[1])
    pad = 0.08 * max(abs(bx2 - bx1), abs(by2 - by1))
    prompt_box = (
        max(0.0, min(bx1, bx2) - pad),
        max(0.0, min(by1, by2) - pad),
        min(float(width - 1), max(bx1, bx2) + pad),
        min(float(height - 1), max(by1, by2) + pad),
    )

    mask, scores = geo.run_open_geos(
        img,
        pos_px,
        neg_px,
        predictor=predictor,
        reference_polygon_px=shp_poly_px,
        box_px=prompt_box,
        multimask_output=True,
    )
    best_score = float(np.max(scores)) if scores.size else 0.0

    # 5) Mask to polygon, then compute overlap metrics.
    sam_poly_full = geo._mask_to_polygon(mask)
    if sam_poly_full is None:
        print("  WARNING: SAM returned empty mask; using shapefile bbox fallback")
        bx1, by1 = lonlat_to_px(shp_bounds[0], shp_bounds[3])
        bx2, by2 = lonlat_to_px(shp_bounds[2], shp_bounds[1])
        sam_poly_full = Polygon([(bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2)])
    sam_px = list(sam_poly_full.exterior.coords)

    sam_geo_coords = [px_to_lonlat(x, y) for x, y in sam_px]
    if sam_geo_coords[0] != sam_geo_coords[-1]:
        sam_geo_coords.append(sam_geo_coords[0])
    sam_geo = Polygon(sam_geo_coords)
    if not sam_geo.is_valid:
        sam_geo = sam_geo.buffer(0)

    iou = shp_poly.intersection(sam_geo).area / shp_poly.union(sam_geo).area
    sam_area = geo._area_m2(sam_geo, lat, min_lon, min_lat)
    diff = sam_area - shp_area
    sign = "+" if diff >= 0 else ""

    print("\n" + "-" * 52)
    print(f"Building : {row.get('建物ID', '?')}")
    print(f"Shapefile: {shp_area:.0f} m²   {len(shp_px) - 1} vertices")
    print(f"SAM      : {sam_area:.0f} m²   score={best_score:.3f}")
    print(f"IoU      : {iou:.3f}")
    print(f"Delta area: {sign}{diff:.0f} m² ({sign}{diff / shp_area * 100:.1f}%)")

    intersection = _largest(shp_poly.intersection(sam_geo))
    shp_only = _largest(shp_poly.difference(sam_geo))
    sam_only = _largest(sam_geo.difference(shp_poly))
    triple = PolygonTriple(
        shp_polygon=shp_poly,
        sam_polygon=sam_geo,
        intersection=intersection,
        shp_only=shp_only,
        sam_only=sam_only,
        iou=iou,
    )

    print("\n" + "-" * 52)
    print("Returned polygons")
    print("-" * 52)
    for name, poly in [
        ("1. Intersection", triple.intersection),
        ("2. Shapefile only (demolished/shrunk)", triple.shp_only),
        ("3. SAM only (new/expanded)", triple.sam_only),
    ]:
        if poly and not poly.is_empty:
            num_vertices = len(list(poly.exterior.coords)) - 1
            rounded_bounds = tuple(round(v, 6) for v in poly.bounds)
            print(f"  {name}: {num_vertices} vertices | bounds={rounded_bounds}")
        else:
            print(f"  {name}: (empty)")

    # Keep CLI compatibility with existing downstream helpers that expect this tuple.
    _ = output
    return shp_poly, sam_geo


def main() -> None:
    parser = argparse.ArgumentParser(description="segment-geospatial building polygon comparison")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--example",
        choices=list(EXAMPLES.keys()),
        help=f"Named example ({', '.join(EXAMPLES)})",
    )
    group.add_argument(
        "--building-idx",
        type=int,
        help="GeoDataFrame row index of the building",
    )
    parser.add_argument(
        "--model-type",
        default="vit_l",
        help="SamGeo model type (vit_b, vit_l, vit_h)",
    )
    parser.add_argument(
        "--n-pos",
        type=int,
        default=24,
        help="Number of interior positive prompt points (default 24)",
    )
    parser.add_argument(
        "--n-edge-pos",
        type=int,
        default=10,
        help="Number of boundary-near positive prompt points (default 10)",
    )
    parser.add_argument(
        "--n-neg",
        type=int,
        default=24,
        help="Number of negative prompt points (default 24)",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.example:
        idx, desc = EXAMPLES[args.example]
        print(f"Example '{args.example}': {desc}")
    else:
        idx = args.building_idx if args.building_idx is not None else 519

    shp_poly, sam_geo = run(
        building_idx=idx,
        output=args.out,
        model_type=args.model_type,
        n_pos=args.n_pos,
        n_neg=args.n_neg,
    )
    output_polygon_as_geojson(shp_poly, sam_geo)
    summary_polygon(shp_poly, sam_geo)
    intersection_geojson(shp_poly, sam_geo)
    disjoint_geojson(shp_poly, sam_geo)


if __name__ == "__main__":
    main()
