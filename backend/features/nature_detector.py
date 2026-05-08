"""
detector.py
===========
For every building in the Onahama shapefile, check whether any forest or
water body exists within a user-specified radius using local OSM data.

Optimized: parses the local OSM file once, then does a fast spatial join
against all buildings — no per-building queries.

Nature types available
----------------------
  water   → natural=water, natural=wetland, landuse=reservoir, landuse=basin
  forest  → natural=wood, landuse=forest

Outputs
-------
  - Prints flagged building indexes
  - Returns dict: { building_idx -> GeoDataFrame of nearby nature features }
  - Saves a GeoJSON with flagged building polygons + metadata

Usage
-----

  python backend/features/nature_detector.py --city onahama --radius 50 --nature water
"""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import requests
from shapely.geometry import mapping, Polygon
from shapely.ops import unary_union

_ROOT    = Path(__file__).parent.parent.parent
_DATA_DIR = _ROOT / "data"
_OSM_DIR = _ROOT / "cache" / "osm"


def _load_default_gdf() -> gpd.GeoDataFrame:
    shp = next(_DATA_DIR.rglob("*.shp"), None)
    if shp is None:
        raise FileNotFoundError("No shapefile found under data/")
    gdf = gpd.read_file(shp).to_crs("EPSG:4326")
    return gdf[gdf.geometry.notnull() & gdf.geometry.is_valid].copy()


def _bbox_from_gdf(study_area_gdf: gpd.GeoDataFrame, offset_deg: float = 0.02) -> tuple[float, float, float, float]:
    min_lon, min_lat, max_lon, max_lat = study_area_gdf.to_crs("EPSG:4326").total_bounds
    return (
        float(min_lon - offset_deg),
        float(min_lat - offset_deg),
        float(max_lon + offset_deg),
        float(max_lat + offset_deg),
    )



def get_osm_file(city: str, cache_dir: Optional[Path] = None) -> Path:
    cache_dir = cache_dir or _OSM_DIR
    city_slug = city.lower().strip().replace(" ", "_")
    osm_path  = cache_dir / f"{city_slug}.osm"

    if osm_path.exists():
        print(f"  Using cached OSM file: {osm_path}")
        return osm_path

    # Step 1: Get bbox — use hardcoded value if available, else Nominatim
    if city_slug in CITY_BBOX:
        bbox_str = CITY_BBOX[city_slug]
        print(f"  Using known bbox for '{city}': {bbox_str}")
    else:
        print(f"  Looking up bounding box for '{city}'...")
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params = {
                    "q": city,
                    "format": "json",
                    "limit": 5,
                    "polygon_geojson": 1,
                    "addressdetails": 1},
            headers={"User-Agent": "geo-mirror-detector/1.0"},
            timeout=15,
        )
        resp.raise_for_status()
        results = resp.json()

        if not results:
            raise ValueError(f"'{city}' not found in Nominatim.")

        def bbox_area(r):
            b = r["boundingbox"]
            return (float(b[1])-float(b[0])) * (float(b[3])-float(b[2]))

        hit     = max(results, key=bbox_area)
        bbox    = hit["boundingbox"]
        min_lat = float(bbox[0])
        max_lat = float(bbox[1])
        min_lon = float(bbox[2])
        max_lon = float(bbox[3])
        bbox_str = f"{min_lon},{min_lat},{max_lon},{max_lat}"

    # Step 2: Download
    SERVERS = [
        "https://overpass-api.de/api/map",
        "https://overpass.kumi.systems/api/map",
    ]

    resp = None
    for server in SERVERS:
        try:
            url = f"{server}?bbox={bbox_str}"
            print(f"  Downloading from: {url}")
            resp = requests.get(url, timeout=(10, 300), stream=True)
            resp.raise_for_status()
            print(f"  Download successful.")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            continue

    if resp is None:
        raise ConnectionError("All servers failed.")

    # Step 3: Save
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(osm_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"  OSM file saved → {osm_path}  ({osm_path.stat().st_size/1024/1024:.1f} MB)")
    return osm_path

def get_osm_file_from_shapefile(
    study_area_gdf: gpd.GeoDataFrame,
    city: str = "dataset",
    cache_dir: Optional[Path] = None,
) -> Path:
    """
    Get the OSM file for the area covered by the shapefile, downloading
    it if not already cached.

    Instead of using Nominatim, derives the bounding box directly from
    the shapefile polygons — takes the furthest polygons and adds an
    offset to form the bbox.

    Parameters
    ----------
    city      : used only for the cache filename e.g. "onahama"
    cache_dir : directory to save OSM files
    """
    cache_dir = cache_dir or _OSM_DIR
    city_slug = city.lower().strip().replace(" ", "_")
    min_lon, min_lat, max_lon, max_lat = _bbox_from_gdf(study_area_gdf)
    bbox_str = f"{min_lon:.6f},{min_lat:.6f},{max_lon:.6f},{max_lat:.6f}"
    bbox_hash = hashlib.sha256(bbox_str.encode("utf-8")).hexdigest()[:16]
    osm_path  = cache_dir / f"{city_slug}_{bbox_hash}.osm"

    if osm_path.exists():
        print(f"  Using cached OSM file: {osm_path}")
        return osm_path

    print(f"  Bbox from shapefile: {bbox_str}")

    # Step 2: Download
    SERVERS = [
        "https://overpass-api.de/api/map",
        "https://overpass.kumi.systems/api/map",
    ]

    resp = None
    for server in SERVERS:
        try:
            url = f"{server}?bbox={bbox_str}"
            print(f"  Downloading from: {url}")
            resp = requests.get(url, timeout=(10, 300), stream=True)
            resp.raise_for_status()
            print(f"  Download successful.")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            continue

    if resp is None:
        raise ConnectionError("All servers failed.")

    # Step 3: Save
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(osm_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"  OSM file saved → {osm_path}  ({osm_path.stat().st_size/1024/1024:.1f} MB)")
    return osm_path

# Nature type definitions.
# Maps user-facing type name → OSM tag key/value pairs to match
NATURE_TYPES = {
    "water": {
        "natural": {
            "water",
            "wetland",
            "coastline",
            "bay",
            "strait"
        },
        "water": {
            "lake",
            "river",
            "reservoir",
            "pond",
            "lagoon",
            "canal",
            "basin"
        },
        "waterway": {
            "river",
            "stream",
            "canal",
            "ditch",
            "drain"
        },
        "landuse": {
            "reservoir",
            "basin"
        }
    },

    "forest": {
        "natural": {"wood"},
        "landuse": {"forest"},
    },

    "grassland": {
        "natural": {"grassland"},
        "landuse": {"meadow"},
    },

    "beach": {
        "natural": {"beach", "sand"},
    },

    "farmland": {
        "landuse": {"farmland", "orchard"},
    },

    "park": {
        "leisure": {"park", "nature_reserve"},
        "boundary": {"protected_area"},
    },
    "green": {
        "natural": {
            "wood",        # forest
            "grassland",   # open grass
            "scrub",       # bushland (important for realism)
            "heath"
        },
        "landuse": {
            "forest",
            "meadow",
            "grass",
            "recreation_ground",
            "village_green"
        },
        "leisure": {
            "park",
            "garden",
            "golf_course",
            "nature_reserve"
        },
        "boundary": {
            "protected_area"
        }
    }
}

VALID_NATURE_TYPES = list(NATURE_TYPES.keys())

# Add this dict near the top of the file, after VALID_NATURE_TYPES:
CITY_BBOX = {
    "onahama": "140.85,36.91,140.94,36.97",
}


# Step 1: Parse local OSM file, filtered by nature type

def fetch_all_nature_features(
    study_area_gdf: gpd.GeoDataFrame,
    nature_types: list[str],
    radius_m: float = 20,
    city: str = "onahama",
    cache_dir: Optional[Path] = None,
) -> gpd.GeoDataFrame:
    """
    Parse the local OSM file and return polygons matching the requested
    nature types (water, forest, or both).

    Parameters
    ----------
    study_area_gdf : GeoDataFrame of all buildings (used for bbox logging only)
    nature_types   : list of nature type strings e.g. ["water"], ["forest"],
                     or ["water", "forest"]
    radius_m       : search radius in metres (used for logging only here)
    """
    #if not _OSM.exists():
    #    raise FileNotFoundError(
    #        f"OSM file not found at {_OSM}\n"
    #        "Download from: https://overpass-api.de/api/map?bbox=140.85,36.91,140.94,36.97\n"
    #        "and save as data/onahama/onahama.osm"
    #    )

    cache_dir = cache_dir or _OSM_DIR
    osm_path = get_osm_file_from_shapefile(
        study_area_gdf=study_area_gdf,
        city=city,
        cache_dir=cache_dir,
    )

    # Build a flat lookup: { osm_tag_key -> set of values to match }
    tag_filters: dict[str, set] = {}
    for ntype in nature_types:
        if ntype not in NATURE_TYPES:
            raise ValueError(f"Unknown nature type '{ntype}'. "
                             f"Valid options: {VALID_NATURE_TYPES}")
        for key, values in NATURE_TYPES[ntype].items():
            tag_filters.setdefault(key, set()).update(values)

    print(f"  Parsing OSM file: {osm_path}")
    print(f"  Filtering for: {nature_types}  →  tags: {dict(tag_filters)}")

    tree = ET.parse(osm_path)
    root = tree.getroot()

    # Build node lookup: id -> (lon, lat).
    nodes: dict[str, tuple[float, float]] = {}
    for node in root.iter("node"):
        nid = node.get("id")
        lat = node.get("lat")
        lon = node.get("lon")
        if nid and lat and lon:
            nodes[nid] = (float(lon), float(lat))

    # Extract matching ways.
    rows = []
    for way in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.iter("tag")}

        # Check if any tag matches our filter
        feature_type = None
        for key, allowed_values in tag_filters.items():
            if tags.get(key) in allowed_values:
                feature_type = tags[key]
                break
        if feature_type is None:
            continue

        # Build polygon from node refs
        coords = []
        for nd in way.iter("nd"):
            ref = nd.get("ref")
            if ref in nodes:
                coords.append(nodes[ref])

        if len(coords) < 3:
            continue

        try:
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            rows.append({"geometry": poly, "feature_type": feature_type})
        except Exception:
            continue

    if not rows:
        print(f"  No valid '{nature_types}' polygons found in OSM file.")
        return gpd.GeoDataFrame(columns=["geometry", "feature_type"], crs="EPSG:4326")

    result = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    print(f"  Total matching features: {len(result)}")
    return result


# Step 2: Buffer each building and spatial join

def check_buildings_near_nature(
    radius_m: float = 20,
    nature_types: list[str] | None = None,
    city: str = "onahama", 
    out_path: str = "forest_water_proximity.geojson",
    gdf: gpd.GeoDataFrame | None = None,
    osm_cache_dir: str | Path | None = None,
) -> dict[int, gpd.GeoDataFrame]:
    """
    For every building in the shapefile, check if any matching nature feature
    exists within radius_m metres.

    Parameters
    ----------
    radius_m      : search radius in metres (default 20)
    nature_types  : list of ["water"], ["forest"], or ["water", "forest"]
                    defaults to both if not specified
    out_path      : output GeoJSON path

    Returns
    -------
    results : dict { building_idx: GeoDataFrame of nearby nature features }
              Only buildings WITH nearby features are included.
    """
    if nature_types is None:
        nature_types = ["water", "forest"]

    # Validate
    for ntype in nature_types:
        if ntype not in VALID_NATURE_TYPES:
            raise ValueError(f"Unknown nature type '{ntype}'. "
                             f"Valid: {VALID_NATURE_TYPES}")

    # Load buildings.
    gdf = (gdf.copy() if gdf is not None else _load_default_gdf())
    cache_dir = Path(osm_cache_dir) if osm_cache_dir is not None else _OSM_DIR
    total = len(gdf)
    print(f"Loaded {total} buildings from shapefile.")
    print(f"Search: nature={nature_types}  radius={radius_m} m\n")

    # Parse OSM for matching nature features.
    print("Loading OSM nature features...")
    nature = fetch_all_nature_features(
        gdf,
        nature_types=nature_types,
        radius_m=radius_m,
        city=city,
        cache_dir=cache_dir,
    )

    if nature.empty:
        print(f"No {nature_types} features found in OSM file.")
        return {}

    # Project to UTM (metres) for accurate buffering.
    UTM = "EPSG:32654"   # UTM zone 54N — covers Onahama, Japan
    gdf_utm    = gdf.to_crs(UTM)
    nature_utm = nature.to_crs(UTM)

    # Buffer each building centroid by radius_m.
    buffers = gpd.GeoDataFrame(
        {"geometry": gdf_utm.geometry.centroid.buffer(radius_m)},
        index=gdf_utm.index,
        crs=UTM,
    )

    # Spatial join.
    print(f"\nRunning spatial join ({total} buildings x {len(nature_utm)} features)...")
    joined = gpd.sjoin(
        buffers,
        nature_utm.reset_index(drop=True),
        how="left",
        predicate="intersects",
    )

    # Collect results.
    results = {}
    flagged = []

    for idx, row in gdf.iterrows():
        if idx not in joined.index:
            continue
        hits = joined.loc[[idx]].dropna(subset=["index_right"])
        if hits.empty:
            continue

        feature_idxs = hits["index_right"].astype(int).tolist()
        nearby       = nature.iloc[feature_idxs].copy()
        results[idx] = nearby
        types        = nearby["feature_type"].unique().tolist()

        flagged.append({
            "type": "Feature",
            "properties": {
                "building_idx":  int(idx),
                "building_id":   str(row.get("建物ID", "")),
                "area_m2":       float(row.get("建物面積", 0)),
                "floors":        str(row.get("建物階数", "")),
                "destroyed":     int(row.get("全壊Flag", 0)),
                "nearby_types":  types,
                "nearby_count":  len(nearby),
                "search_radius": radius_m,
                "nature_filter": nature_types,
            },
            "geometry": mapping(row.geometry),
        })

    # Summary.
    print(f"\n{'='*52}")
    print(f"Nature filter : {nature_types}")
    print(f"Search radius : {radius_m} m")
    print(f"Buildings flagged: {len(results)} / {total}  ({len(results)/total*100:.1f}%)")
    print(f"\nFlagged building indexes:")
    print(f"  {sorted(results.keys())}")

    # Save GeoJSON.
    feature_collection = {"type": "FeatureCollection", "features": flagged}
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(feature_collection, f, indent=2, ensure_ascii=False)
    print(f"\nGeoJSON saved -> {out_path}")

    return results


# Entry point

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect nature features within radius of each building",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python detector.py                                   # water+forest, 20m
  python detector.py --radius 200 --nature water       # water only, 200m
  python detector.py --radius 30  --nature forest      # forest only, 30m
  python detector.py --radius 500 --nature water forest  # both, 500m
        """
    )
    parser.add_argument(
        "--radius", type=float, default=20,
        help="Search radius in metres (default: 20)",
    )
    parser.add_argument(
        "--nature", nargs="+", choices=VALID_NATURE_TYPES,
        default=["water", "forest"],
        help="Nature type(s) to search for: water, forest, or both (default: water forest)",
    )
    parser.add_argument(
        "--out", default="forest_water_proximity.geojson",
        help="Output GeoJSON file path",
    )
    parser.add_argument(
    "--city", type=str, default="onahama",
    help="City name to search OSM data for (default: onahama)",
)
    args = parser.parse_args()

    results = check_buildings_near_nature(
        radius_m=args.radius,
        nature_types=args.nature,
        city=args.city,
        out_path=args.out,
    )

    print(f"\nTotal flagged: {len(results)} buildings")


if __name__ == "__main__":
    main()
