"""
road_detector.py
================
For every building in the Onahama shapefile, check whether any road
exists within a user-specified radius using local OSM data.

The city is user-specified. The OSM file is downloaded once and cached.

Road types available
--------------------
  major   → motorway, trunk, primary
  minor   → secondary, tertiary, residential, unclassified
  path    → footway, path, cycleway, steps, pedestrian
  service → service, living_street, track
  all     → all of the above

Outputs
-------
  - Prints flagged building indexes
  - Returns dict: { building_idx -> GeoDataFrame of nearby road features }
  - Saves a GeoJSON with flagged building polygons + metadata

Usage
-----
  python road_detector.py                                     # all roads, 20m, onahama
  python road_detector.py --city tokyo --radius 50 --roads major
  python road_detector.py --city osaka --radius 30 --roads minor
  python road_detector.py --city onahama --radius 100 --roads major minor
  python road_detector.py --roads all --radius 20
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
from shapely.geometry import mapping, LineString
from shapely.ops import unary_union

_ROOT    = Path(__file__).parent.parent.parent
_DATA_DIR = _ROOT / "data"
_OSM_DIR = _ROOT / "cache" / "osm"

# Road type definitions.
ROAD_TYPES = {
    "major":   {"motorway", "trunk", "primary", "motorway_link",
                "trunk_link", "primary_link"},
    "minor":   {"secondary", "tertiary", "residential", "unclassified",
                "secondary_link", "tertiary_link"},
    "path":    {"footway", "path", "cycleway", "steps", "pedestrian",
                "bridleway"},
    "service": {"service", "living_street", "track"},
}

VALID_ROAD_TYPES = list(ROAD_TYPES.keys()) + ["all"]

def _load_default_gdf() -> gpd.GeoDataFrame:
    """
    Lazy fallback for CLI usage when API does not pass an in-memory GeoDataFrame.
    """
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


def _bbox_cache_slug(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> str:
    raw = f"{min_lon:.6f},{min_lat:.6f},{max_lon:.6f},{max_lat:.6f}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# OSM download (same logic as detector.py)

def get_osm_file(city: str, cache_dir: Optional[Path] = None) -> Path:
    """
    Get the OSM file for a city, downloading it if not already cached.

    Parameters
    ----------
    city      : city name e.g. "tokyo", "onahama", "osaka"
    cache_dir : directory to save OSM files (default: data/onahama/)

    Returns
    -------
    Path to the local .osm file
    """
    cache_dir = cache_dir or _OSM_DIR
    city_slug = city.lower().strip().replace(" ", "_")
    osm_path  = cache_dir / f"{city_slug}.osm"

    # Return cached file if it exists
    if osm_path.exists():
        print(f"  Using cached OSM file: {osm_path}")
        return osm_path

    # Step 1: Get bounding box of the city from Nominatim (OSM geocoder)
    print(f"  Looking up bounding box for '{city}'...")
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={
            "q":              city,
            "format":         "json",
            "limit":          1,
            "featuretype":    "city",
            "addressdetails": 1,
        },
        headers={"User-Agent": "geo-mirror-road-detector/1.0"},
        timeout=15,
    )
    resp.raise_for_status()
    results = resp.json()

    if not results:
        raise ValueError(f"City '{city}' not found in Nominatim.")

    hit     = results[0]
    bbox    = hit["boundingbox"]
    min_lat = float(bbox[0])
    max_lat = float(bbox[1])
    min_lon = float(bbox[2])
    max_lon = float(bbox[3])

    # Warn if bounding box is large
    lat_span = max_lat - min_lat
    lon_span = max_lon - min_lon
    area_deg = lat_span * lon_span

    if area_deg > 0.5:
        print(f"  WARNING: bounding box is large ({lat_span:.3f}° x {lon_span:.3f}°) "
              f"— OSM file may be very large.")
        print(f"  Consider using a more specific city name "
              f"e.g. 'Kyoto city' instead of 'Kyoto'.")

        print(f"  Bounding box: S={min_lat:.5f} N={max_lat:.5f} "
              f"W={min_lon:.5f} E={max_lon:.5f}")

    # Step 2: Download OSM data for that bounding box via Overpass
    query = f"""
    [out:xml][timeout:180];
    (
      node({min_lat},{min_lon},{max_lat},{max_lon});
      way({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out body;
    >;
    out skel qt;
    """

    OVERPASS_SERVERS = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]

    resp = None
    for server in OVERPASS_SERVERS:
        try:
            print(f"  Downloading OSM data from {server} ...")
            resp = requests.post(
                server,
                data={"data": query},
                timeout=180,
                stream=True,
            )
            resp.raise_for_status()
            print(f"  Download successful.")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            continue

    if resp is None:
        raise ConnectionError("All Overpass servers failed.")

    # Step 3: Save to file
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(osm_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"  OSM file saved → {osm_path}  "
          f"({osm_path.stat().st_size / 1024 / 1024:.1f} MB)")
    return osm_path


def get_osm_file_from_study_area(
    study_area_gdf: gpd.GeoDataFrame,
    city: str = "dataset",
    cache_dir: Optional[Path] = None,
) -> Path:
    """
    Build/download OSM by shapefile bbox and cache it to disk.
    """
    cache_dir = cache_dir or _OSM_DIR
    min_lon, min_lat, max_lon, max_lat = _bbox_from_gdf(study_area_gdf)
    slug = _bbox_cache_slug(min_lon, min_lat, max_lon, max_lat)
    city_slug = city.lower().strip().replace(" ", "_")
    osm_path = cache_dir / f"{city_slug}_{slug}.osm"

    if osm_path.exists():
        print(f"  Using cached OSM file: {osm_path}")
        return osm_path

    query = f"""
    [out:xml][timeout:180];
    (
      node({min_lat},{min_lon},{max_lat},{max_lon});
      way({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out body;
    >;
    out skel qt;
    """

    OVERPASS_SERVERS = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]

    resp = None
    for server in OVERPASS_SERVERS:
        try:
            print(f"  Downloading OSM data from {server} for bbox {slug} ...")
            resp = requests.post(
                server,
                data={"data": query},
                timeout=180,
                stream=True,
            )
            resp.raise_for_status()
            print("  Download successful.")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            continue

    if resp is None:
        raise ConnectionError("All Overpass servers failed.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(osm_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"  OSM file saved → {osm_path}  ({osm_path.stat().st_size / 1024 / 1024:.1f} MB)")
    return osm_path


# Step 1: Parse local OSM file, filtered by road type

def fetch_all_road_features(
    road_types: list[str],
    city: str = "onahama",
    study_area_gdf: gpd.GeoDataFrame | None = None,
    cache_dir: Optional[Path] = None,
) -> gpd.GeoDataFrame:
    """
    Parse the local OSM file and return LineStrings matching the requested
    road types.

    Parameters
    ----------
    road_types : list e.g. ["major"], ["minor"], ["major", "minor"], ["all"]
    city       : city name — OSM file is downloaded/cached automatically

    Returns
    -------
    GeoDataFrame of road LineStrings in EPSG:4326
    """
    cache_dir = cache_dir or _OSM_DIR

    # Get (or download) OSM from study-area bbox when available.
    if study_area_gdf is not None:
        osm_path = get_osm_file_from_study_area(
            study_area_gdf=study_area_gdf,
            city=city,
            cache_dir=cache_dir,
        )
    else:
        osm_path = get_osm_file(city, cache_dir=cache_dir)

    # Expand "all"
    if "all" in road_types:
        road_types = list(ROAD_TYPES.keys())

    # Validate
    for rtype in road_types:
        if rtype not in ROAD_TYPES:
            raise ValueError(f"Unknown road type '{rtype}'. "
                             f"Valid options: {VALID_ROAD_TYPES}")

    # Build flat set of allowed OSM highway values
    allowed_values: set[str] = set()
    for rtype in road_types:
        allowed_values.update(ROAD_TYPES[rtype])

    print(f"  Parsing OSM file: {osm_path}")
    print(f"  Filtering for road types: {road_types}")
    print(f"  OSM highway values: {sorted(allowed_values)}")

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

    # Extract matching ways as LineStrings.
    rows = []
    for way in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.iter("tag")}

        highway_val = tags.get("highway")
        if highway_val not in allowed_values:
            continue

        coords = []
        for nd in way.iter("nd"):
            ref = nd.get("ref")
            if ref in nodes:
                coords.append(nodes[ref])

        if len(coords) < 2:
            continue

        try:
            line = LineString(coords)
            if not line.is_valid or line.is_empty:
                continue
            rows.append({
                "geometry":  line,
                "road_type": next(
                    (rtype for rtype, vals in ROAD_TYPES.items()
                     if highway_val in vals), "unknown"
                ),
                "highway":   highway_val,
                "name":      tags.get("name", ""),
            })
        except Exception:
            continue

    if not rows:
        print(f"  No valid road features found for types: {road_types}")
        return gpd.GeoDataFrame(
            columns=["geometry", "road_type", "highway", "name"],
            crs="EPSG:4326"
        )

    result = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    print(f"  Total road features: {len(result)}")
    for rtype in road_types:
        count = len(result[result["road_type"] == rtype])
        print(f"    {rtype}: {count} road segments")

    return result


# Step 2: Buffer each building and spatial join

def check_buildings_near_roads(
    radius_m: float = 20,
    road_types: list[str] | None = None,
    city: str = "onahama",
    out_path: str = "road_proximity.geojson",
    gdf: gpd.GeoDataFrame | None = None,
    osm_cache_dir: str | Path | None = None,
) -> dict[int, gpd.GeoDataFrame]:
    """
    For every building in the shapefile, check if any matching road exists
    within radius_m metres.

    Parameters
    ----------
    radius_m   : search radius in metres (default 20)
    road_types : list from ["major", "minor", "path", "service", "all"]
    city       : city name for OSM data (default: onahama)
    out_path   : output GeoJSON path

    Returns
    -------
    results : dict { building_idx: GeoDataFrame of nearby road features }
    """
    if road_types is None:
        road_types = ["all"]
    if "all" in road_types:
        road_types = ["all"]

    gdf = (gdf.copy() if gdf is not None else _load_default_gdf())
    cache_dir = Path(osm_cache_dir) if osm_cache_dir is not None else _OSM_DIR
    total = len(gdf)
    print(f"Search: road_types={road_types}  radius={radius_m} m  city={city}\n")

    # Parse OSM for matching road features.
    print("Loading OSM road features...")
    roads = fetch_all_road_features(
        road_types=road_types,
        city=city,
        study_area_gdf=gdf,
        cache_dir=cache_dir,
    )

    if roads.empty:
        print(f"No {road_types} road features found.")
        return {}

    # Project to UTM (metres).
    UTM = "EPSG:32654"
    gdf_utm   = gdf.to_crs(UTM)
    roads_utm = roads.to_crs(UTM)

    # Buffer each building centroid.
    buffers = gpd.GeoDataFrame(
        {"geometry": gdf_utm.geometry.centroid.buffer(radius_m)},
        index=gdf_utm.index,
        crs=UTM,
    )

    # Spatial join.
    print(f"\nRunning spatial join ({total} buildings x {len(roads_utm)} roads)...")
    joined = gpd.sjoin(
        buffers,
        roads_utm.reset_index(drop=True),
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

        feature_idxs   = hits["index_right"].astype(int).tolist()
        nearby         = roads.iloc[feature_idxs].copy()
        results[idx]   = nearby
        road_type_list = nearby["road_type"].unique().tolist()
        highway_list   = nearby["highway"].unique().tolist()

        flagged.append({
            "type": "Feature",
            "properties": {
                "building_idx":       int(idx),
                "building_id":        str(row.get("建物ID", "")),
                "area_m2":            float(row.get("建物面積", 0)),
                "floors":             str(row.get("建物階数", "")),
                "destroyed":          int(row.get("全壊Flag", 0)),
                "nearby_road_types":  road_type_list,
                "nearby_highways":    highway_list,
                "nearby_count":       len(nearby),
                "search_radius":      radius_m,
                "road_filter":        road_types,
                "city":               city,
            },
            "geometry": mapping(row.geometry),
        })

    # Summary.
    print(f"\n{'='*52}")
    print(f"City          : {city}")
    print(f"Road filter   : {road_types}")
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
        description="Detect roads within radius of each building",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Road types:
  major   → motorway, trunk, primary
  minor   → secondary, tertiary, residential
  path    → footway, cycleway, steps, pedestrian
  service → service, living_street, track
  all     → all of the above (default)

Examples:
  python road_detector.py
  python road_detector.py --city tokyo  --radius 50  --roads major
  python road_detector.py --city osaka  --radius 30  --roads minor
  python road_detector.py --city onahama --radius 100 --roads major minor
        """
    )
    parser.add_argument("--radius", type=float, default=20,
                        help="Search radius in metres (default: 20)")
    parser.add_argument("--roads", nargs="+", choices=VALID_ROAD_TYPES,
                        default=["all"],
                        help="Road type(s): major, minor, path, service, all")
    parser.add_argument("--city", type=str, default="onahama",
                        help="City name for OSM data (default: onahama)")
    parser.add_argument("--out", default="road_proximity.geojson")
    args = parser.parse_args()

    results = check_buildings_near_roads(
        radius_m=args.radius,
        road_types=args.roads,
        city=args.city,
        out_path=args.out,
    )

    print(f"\nTotal flagged: {len(results)} buildings")


if __name__ == "__main__":
    main()
