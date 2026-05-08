"""
roof_color_detector.py
======================
Given a color name, return all buildings in the Onahama shapefile whose
roof matches that color (approximately), by sampling pixels from Google
Maps satellite tiles.

Tile caching
------------
Satellite tiles are cached to disk in data/tile_cache/ so repeated runs
(e.g. searching for different colors) reuse cached tiles — zero API calls
after the first run.

How it works
------------
For each building:
  1. Fetch (or load from cache) a satellite tile centered on the building
  2. Sample pixels inside the building's shapefile polygon
  3. Compute the dominant color (median RGB, shadows filtered out)
  4. Convert to HSV and compare to the target color
  5. If within tolerance, flag the building

Color matching uses HSV space:
  - Hue distance        (catches dark red, orange-red, brick red, etc.)
  - Saturation check    (avoids matching grey roofs as a chromatic color)
  - Value check         (avoids matching black shadows)

Supported color names
---------------------
  red, orange, yellow, green, blue, purple, pink, brown, grey, white, black

Usage
-----
  python roof_color_detector.py --color red
  python roof_color_detector.py --color blue --tolerance 30
  python roof_color_detector.py --color grey --out grey_roofs.geojson

From app.py:
  from backend.satellite.roof_color_detector import find_buildings_by_roof_color
  results = find_buildings_by_roof_color(color="red")
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import geopandas as gpd
from PIL import Image
from shapely.geometry import mapping

_ROOT           = Path(__file__).parent.parent.parent
_SHP_DIR        = _ROOT / "data/onahama"
_SHP            = next(_SHP_DIR.rglob("*.shp"), None)
_TILE_CACHE_DIR = _ROOT / "data" / "tile_cache"
_TILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Load shapefile once at import time.
if _SHP is None:
    raise FileNotFoundError("No shapefile found under data/onahama/")

_GDF = gpd.read_file(_SHP).to_crs("EPSG:4326")
_GDF = _GDF[_GDF.geometry.notnull() & _GDF.geometry.is_valid].copy()
print(f"Shapefile loaded: {len(_GDF)} buildings.")


# Named color definitions in HSV.
# Hue: 0-360, Saturation: 0-100, Value: 0-100
# Achromatic colors (grey, white, black) set hue=None — hue is ignored

COLOR_HSV: dict[str, dict] = {
    "red":    {"hue": 0,   "sat_min": 40, "val_min": 30},
    "orange": {"hue": 30,  "sat_min": 40, "val_min": 30},
    "yellow": {"hue": 60,  "sat_min": 40, "val_min": 30},
    "green":  {"hue": 120, "sat_min": 30, "val_min": 20},
    "blue":   {"hue": 210, "sat_min": 30, "val_min": 20},
    "purple": {"hue": 270, "sat_min": 30, "val_min": 20},
    "pink":   {"hue": 330, "sat_min": 20, "val_min": 50},
    "brown":  {"hue": 20,  "sat_min": 20, "val_min": 15},
    "grey":   {"hue": None, "sat_min": 0, "sat_max": 25, "val_min": 20, "val_max": 80},
    "white":  {"hue": None, "sat_min": 0, "sat_max": 20, "val_min": 80, "val_max": 100},
    "black":  {"hue": None, "sat_min": 0, "sat_max": 20, "val_min": 0,  "val_max": 20},
}

VALID_COLORS = list(COLOR_HSV.keys())


# Tile caching

def _fetch_cached(
    lat: float,
    lon: float,
    zoom: int = 19,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """
    Fetch a satellite tile, using disk cache if available.

    Cache key is (lat, lon) rounded to 4 decimal places (~11m precision).
    Buildings within ~11m of each other share the same cached tile.
    Tiles are stored as .pkl files in data/tile_cache/.

    Parameters
    ----------
    lat, lon : center coordinates
    zoom     : Google Maps zoom level

    Returns
    -------
    (PIL.Image, (min_lon, min_lat, max_lon, max_lat))
    """
    # Round to 4dp so nearby buildings share cache entries
    lat_r      = round(lat, 4)
    lon_r      = round(lon, 4)
    cache_key  = f"{lat_r}_{lon_r}_{zoom}"
    cache_path = _TILE_CACHE_DIR / f"{cache_key}.pkl"

    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    # Search all cached tiles to find one whose bounds contain this point
    for pkl_file in _TILE_CACHE_DIR.glob(f"*_{zoom}.pkl"):
        with open(pkl_file, "rb") as f:
            img, bounds = pickle.load(f)
        min_lon, min_lat, max_lon, max_lat = bounds
        if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat:
            return img, bounds

    # Not found in any cached tile — fetch from API and cache
    import sys
    sys.path.insert(0, str(_ROOT))
    from backend.satellite.fetch_satellite import fetch_satellite
    img, bounds = fetch_satellite(lat, lon, zoom=zoom)
    with open(cache_path, "wb") as f:
        pickle.dump((img, bounds), f)
    return img, bounds


# Color helpers

def rgb_to_hsv(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert RGB (0-255) to HSV (H: 0-360, S: 0-100, V: 0-100)."""
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    cmax    = max(r, g, b)
    cmin    = min(r, g, b)
    diff    = cmax - cmin

    if diff == 0:
        h = 0.0
    elif cmax == r:
        h = (60 * ((g - b) / diff)) % 360
    elif cmax == g:
        h = 60 * ((b - r) / diff) + 120
    else:
        h = 60 * ((r - g) / diff) + 240

    s = 0.0 if cmax == 0 else (diff / cmax) * 100
    v = cmax * 100

    return h, s, v


def hue_distance(h1: float, h2: float) -> float:
    """Circular distance between two hues (0-360)."""
    diff = abs(h1 - h2) % 360
    return min(diff, 360 - diff)


def is_color_match(
    r: float, g: float, b: float,
    color_name: str,
    hue_tolerance: float = 25,
) -> bool:
    """
    Check if an RGB color approximately matches a named color using HSV.

    For chromatic colors: checks hue distance + saturation + value.
    For achromatic colors (grey, white, black): checks saturation + value only.
    """
    if color_name not in COLOR_HSV:
        raise ValueError(f"Unknown color '{color_name}'. Valid: {VALID_COLORS}")

    h, s, v = rgb_to_hsv(r, g, b)
    spec    = COLOR_HSV[color_name]

    if spec["hue"] is None:
        # Achromatic — match by saturation + value range only
        return (spec["sat_min"] <= s <= spec.get("sat_max", 100) and
                spec["val_min"] <= v <= spec.get("val_max", 100))

    # Chromatic — check saturation, value, then hue distance
    if s < spec["sat_min"]:
        return False   # too grey/washed out
    if v < spec["val_min"]:
        return False   # too dark

    return hue_distance(h, spec["hue"]) <= hue_tolerance


# Pixel sampling

def dominant_roof_color(
    img: Image.Image,
    bounds: tuple[float, float, float, float],
    building_polygon,
) -> tuple[float, float, float]:
    """
    Sample pixels inside the building polygon from a satellite tile
    and return the median RGB as the dominant roof color.

    Filters out near-black pixels (shadows, dark edges) before computing
    the median so shadow areas don't skew the result.

    Parameters
    ----------
    img              : PIL satellite tile (RGB)
    bounds           : (min_lon, min_lat, max_lon, max_lat) of the tile
    building_polygon : Shapely polygon of the building footprint

    Returns
    -------
    (r, g, b) median color of non-shadow pixels inside the polygon
    """
    W, H = img.size
    min_lon, min_lat, max_lon, max_lat = bounds

    def ll2px(lon, lat):
        x = (lon - min_lon) / (max_lon - min_lon) * W
        y = (max_lat - lat) / (max_lat - min_lat) * H
        return x, y

    # Get building bounding box in pixel space
    bx1, by1, bx2, by2 = building_polygon.bounds
    px1, py1 = ll2px(bx1, by2)
    px2, py2 = ll2px(bx2, by1)

    px1 = max(0, int(px1)); py1 = max(0, int(py1))
    px2 = min(W, int(px2)); py2 = min(H, int(py2))

    if px2 <= px1 or py2 <= py1:
        return (128.0, 128.0, 128.0)  # fallback grey

    # Crop to building bounding box
    crop   = img.crop((px1, py1, px2, py2)).convert("RGB")
    pixels = np.array(crop).reshape(-1, 3).astype(float)

    if len(pixels) == 0:
        return (128.0, 128.0, 128.0)

    # Filter out near-black pixels (shadows, edges)
    brightness = pixels.mean(axis=1)
    pixels     = pixels[brightness > 30]

    if len(pixels) == 0:
        return (128.0, 128.0, 128.0)

    return (
        float(np.median(pixels[:, 0])),
        float(np.median(pixels[:, 1])),
        float(np.median(pixels[:, 2])),
    )


# Main function

def find_buildings_by_roof_color(
    color: str,
    hue_tolerance: float = 25,
    zoom: int = 19,
    out_path: str = "roof_color_results.geojson",
) -> dict[int, dict]:
    """
    Find all buildings whose roof matches the given color.

    Satellite tiles are cached to disk — the first run fetches from the
    Google Maps API, subsequent runs use the cache (no API calls).

    Parameters
    ----------
    color         : one of: red, orange, yellow, green, blue, purple,
                    pink, brown, grey, white, black
    hue_tolerance : how loosely to match hue (default 25 degrees)
    zoom          : satellite tile zoom level (default 19)
    out_path      : output GeoJSON path

    Returns
    -------
    dict { building_idx: {"rgb": (r,g,b), "hsv": (h,s,v)} }
    Only matched buildings are included.
    """
    color = color.lower().strip()
    if color not in VALID_COLORS:
        raise ValueError(f"Unknown color '{color}'. Valid: {VALID_COLORS}")

    gdf   = _GDF.copy()
    total = len(gdf)

    # Count cached tiles
    cached = sum(1 for _ in _TILE_CACHE_DIR.glob("*.pkl"))
    print(f"Scanning {total} buildings for '{color}' roofs "
          f"(tolerance=±{hue_tolerance}°)...")
    print(f"Tile cache: {cached} tiles already cached in {_TILE_CACHE_DIR}\n")

    results = {}
    flagged = []
    _prefetch_all_tiles(gdf, zoom=zoom)

    for i, (idx, row) in enumerate(gdf.iterrows()):
        centroid    = row.geometry.centroid
        lat, lon    = centroid.y, centroid.x
        cache_key   = f"{round(lat,4)}_{round(lon,4)}_{zoom}"
        from_cache  = (_TILE_CACHE_DIR / f"{cache_key}.pkl").exists()

        print(f"  [{i+1}/{total}]  idx={idx}  "
              f"{'(cache)' if from_cache else '(API)'  }", end="  ")

        try:
            img, bounds = _fetch_cached(lat, lon, zoom=zoom)
            r, g, b     = dominant_roof_color(img, bounds, row.geometry)
            h, s, v     = rgb_to_hsv(r, g, b)
            match       = is_color_match(r, g, b, color, hue_tolerance)

            print(f"RGB=({r:.0f},{g:.0f},{b:.0f})  "
                  f"HSV=({h:.0f}°,{s:.0f}%,{v:.0f}%)  "
                  f"{'✓ MATCH' if match else '–'}")

            if match:
                results[idx] = {"rgb": (r, g, b), "hsv": (h, s, v)}
                flagged.append({
                    "type": "Feature",
                    "properties": {
                        "building_idx": int(idx),
                        "building_id":  str(row.get("建物ID", "")),
                        "area_m2":      float(row.get("建物面積", 0)),
                        "floors":       str(row.get("建物階数", "")),
                        "destroyed":    int(row.get("全壊Flag", 0)),
                        "roof_color":   color,
                        "roof_rgb":     [round(r), round(g), round(b)],
                        "roof_hsv":     [round(h), round(s), round(v)],
                    },
                    "geometry": mapping(row.geometry),
                })

        except Exception as e:
            print(f"ERROR: {e}")
            continue

    # Summary.
    print(f"\n{'='*52}")
    print(f"Color         : {color}")
    print(f"Hue tolerance : ±{hue_tolerance}°")
    print(f"Matched       : {len(results)} / {total}  "
          f"({len(results)/total*100:.1f}%)")
    print(f"Tile cache    : {len(list(_TILE_CACHE_DIR.glob('*.pkl')))} tiles "
          f"stored in {_TILE_CACHE_DIR}")
    print(f"\nMatched building indexes:")
    print(f"  {sorted(results.keys())}")

    # Save GeoJSON.
    feature_collection = {
        "type":     "FeatureCollection",
        "features": flagged,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(feature_collection, f, indent=2, ensure_ascii=False)
    print(f"\nGeoJSON saved -> {out_path}")

    return results


# Tile prefetch helper.

def _prefetch_all_tiles(gdf: gpd.GeoDataFrame, zoom: int = 19) -> None:
    """
    Pre-fetch all satellite tiles needed to cover all buildings in gdf.
    Uses fetch_tiles_for_buildings which fetches a grid of tiles covering
    the entire area — far fewer API calls than one per building.
    """
    import sys
    sys.path.insert(0, str(_ROOT))
    from backend.satellite.fetch_satellite import fetch_tiles_for_buildings

    already_cached = len(list(_TILE_CACHE_DIR.glob("*.pkl")))
    print(f"Pre-fetching tiles for entire area (zoom={zoom})...")
    print(f"  {already_cached} tiles already cached.")

    count = 0
    for img, bounds in fetch_tiles_for_buildings(gdf, zoom=zoom):
        min_lon, min_lat, max_lon, max_lat = bounds
        center_lat = (min_lat + max_lat) / 2
        center_lon = (min_lon + max_lon) / 2
        lat_r      = round(center_lat, 4)
        lon_r      = round(center_lon, 4)
        cache_key  = f"{lat_r}_{lon_r}_{zoom}"
        cache_path = _TILE_CACHE_DIR / f"{cache_key}.pkl"

        if not cache_path.exists():
            with open(cache_path, "wb") as f:
                pickle.dump((img, bounds), f)
            count += 1

    print(f"  {count} new tiles cached. Total: "
          f"{len(list(_TILE_CACHE_DIR.glob('*.pkl')))} tiles.\n")

# Entry point

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find buildings by roof color from satellite imagery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available colors: {', '.join(VALID_COLORS)}

Examples:
  python roof_color_detector.py --color red
  python roof_color_detector.py --color blue --tolerance 30
  python roof_color_detector.py --color grey --out grey_roofs.geojson
        """
    )
    parser.add_argument("--color",     type=str, required=True,
                        choices=VALID_COLORS,
                        help="Roof color to search for")
    parser.add_argument("--tolerance", type=float, default=25,
                        help="Hue tolerance in degrees (default: 25)")
    parser.add_argument("--zoom",      type=int,   default=19,
                        help="Satellite tile zoom level (default: 19)")
    parser.add_argument("--out",       default="roof_color_results.geojson",
                        help="Output GeoJSON path")
    args = parser.parse_args()

    find_buildings_by_roof_color(
        color=args.color,
        hue_tolerance=args.tolerance,
        zoom=args.zoom,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
