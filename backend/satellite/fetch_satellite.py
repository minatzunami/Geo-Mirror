"""
Google Maps Static API satellite image fetching.

Single tile:
    image, bounds = fetch_satellite(lat, lon)

All tiles covering a bounding box (for fine-tuning prep):
    tiles = fetch_tiles_for_bounds(min_lon, min_lat, max_lon, max_lat)
    # tiles: list of (PIL.Image, (min_lon, min_lat, max_lon, max_lat))

All tiles covering buildings in a GeoDataFrame:
    tiles = fetch_tiles_for_buildings(gdf)

API key is read from the GSV_APIKEY or GOOGLE_MAPS_API_KEY environment variable (or .env file).
"""

import io
import os
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import requests
from PIL import Image

# API key.

def _load_api_key() -> str:
    """Load Google Maps API key from environment or .env file."""
    key = os.getenv("GSV_APIKEY") or os.getenv("GOOGLE_MAPS_API_KEY")
    if not key:
        try:
            from dotenv import load_dotenv
            load_dotenv(Path(__file__).parent.parent.parent / ".env")
            key = os.getenv("GSV_APIKEY") or os.getenv("GOOGLE_MAPS_API_KEY")
        except ImportError:
            pass
    if not key:
        raise ValueError(
            "Google Maps API key not found. "
            "Set GSV_APIKEY in your .env file or as an environment variable."
        )
    return key


# Geometry helpers.

def _meters_per_pixel(lat: float, zoom: int) -> float:
    return 156543.03392 * np.cos(np.radians(lat)) / (2 ** zoom)


def _compute_bounds(
    center_lat: float,
    center_lon: float,
    zoom: int = 19,
    w: int = 640,
    h: int = 640,
) -> tuple[float, float, float, float]:
    """Return (min_lon, min_lat, max_lon, max_lat) for a tile."""
    mpp  = _meters_per_pixel(center_lat, zoom)
    dlat = (h * mpp) / 111320 / 2
    dlon = (w * mpp) / (111320 * np.cos(np.radians(center_lat))) / 2
    return (center_lon - dlon, center_lat - dlat,
            center_lon + dlon, center_lat + dlat)


def _tile_centers(
    bbox: tuple[float, float, float, float],
    zoom: int = 19,
    size: int = 640,
    overlap: float = 0.2,
) -> list[tuple[float, float]]:
    """
    Generate (lat, lon) center points tiling *bbox* with optional overlap.

    Args:
        bbox:    (min_lon, min_lat, max_lon, max_lat)
        overlap: Fraction of tile size to overlap adjacent tiles (0–0.5).
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    center_lat = (min_lat + max_lat) / 2

    mpp     = _meters_per_pixel(center_lat, zoom)
    step_m  = size * mpp * (1 - overlap)
    dlat_step = step_m / 111320
    dlon_step = step_m / (111320 * np.cos(np.radians(center_lat)))

    half_lat = (size * mpp / 111320) / 2
    half_lon = (size * mpp / (111320 * np.cos(np.radians(center_lat)))) / 2

    centers: list[tuple[float, float]] = []
    lat = min_lat + half_lat
    while lat < max_lat:
        lon = min_lon + half_lon
        while lon < max_lon:
            centers.append((lat, lon))
            lon += dlon_step
        lat += dlat_step
    return centers


# Core fetch.

_STATIC_MAP_URL = "https://maps.googleapis.com/maps/api/staticmap"


def fetch_satellite(
    center_lat: float,
    center_lon: float,
    zoom: int = 19,
    size: int = 640,
    api_key: str | None = None,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """
    Fetch a single satellite tile centred on (center_lat, center_lon).

    Returns:
        image:  PIL.Image (RGB, size×size px)
        bounds: (min_lon, min_lat, max_lon, max_lat) in WGS-84
    """
    if not isinstance(size, int) or size <= 0:
        raise ValueError(f"Invalid Static Maps size: {size!r}. Expected a positive integer.")
    if not isinstance(zoom, int) or zoom <= 0:
        raise ValueError(f"Invalid Static Maps zoom: {zoom!r}. Expected a positive integer.")

    key = api_key or _load_api_key()
    params = {
        "center":   f"{center_lat},{center_lon}",
        "zoom":     zoom,
        "size":     f"{size}x{size}",
        "maptype":  "satellite",
        "key":      key,
    }
    resp = requests.get(_STATIC_MAP_URL, params=params, timeout=15)
    if not resp.ok:
        # Surface diagnostics without echoing full request URL (contains API key).
        body_preview = resp.text[:300].replace("\n", " ").strip() if resp.text else ""
        raise RuntimeError(
            "Google Static Maps request failed "
            f"(status={resp.status_code}). "
            f"request=center:{center_lat},{center_lon} zoom:{zoom} size:{size}x{size} maptype:satellite. "
            f"response={body_preview}"
        )
    image  = Image.open(io.BytesIO(resp.content)).convert("RGB")
    bounds = _compute_bounds(center_lat, center_lon, zoom=zoom, w=size, h=size)
    return image, bounds


# Multi-tile fetching.

def fetch_tiles_for_bounds(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    zoom: int = 19,
    size: int = 640,
    overlap: float = 0.2,
    delay: float = 0.3,
    api_key: str | None = None,
) -> Iterator[tuple[Image.Image, tuple[float, float, float, float]]]:
    """
    Yield (image, bounds) for every satellite tile covering the given bounding box.

    Args:
        min_lon, min_lat, max_lon, max_lat: WGS-84 bounding box.
        zoom:    Google Maps zoom level (19 = ~0.3 m/px).
        size:    Tile pixel size (default 640).
        overlap: Tile overlap fraction (default 0.2 = 20%).
        delay:   Seconds between API calls to avoid rate-limiting.
        api_key: Override API key (falls back to .env).

    Yields:
        (PIL.Image, (min_lon, min_lat, max_lon, max_lat)) for each tile.
    """
    key     = api_key or _load_api_key()
    centers = _tile_centers((min_lon, min_lat, max_lon, max_lat), zoom, size, overlap)
    print(f"Fetching {len(centers)} tiles (zoom={zoom}, size={size}, overlap={overlap:.0%})")

    for i, (lat, lon) in enumerate(centers):
        try:
            image, bounds = fetch_satellite(lat, lon, zoom=zoom, size=size, api_key=key)
            yield image, bounds
            if i < len(centers) - 1:
                time.sleep(delay)
        except Exception as e:
            print(f"  WARNING: tile {i} ({lat:.5f}, {lon:.5f}) failed: {e}")


def fetch_tiles_for_buildings(
    gdf,                        # geopandas.GeoDataFrame in any CRS
    zoom: int = 19,
    size: int = 640,
    overlap: float = 0.2,
    delay: float = 0.3,
    api_key: str | None = None,
) -> Iterator[tuple[Image.Image, tuple[float, float, float, float]]]:
    """
    Yield (image, bounds) for every satellite tile covering all buildings in *gdf*.

    The GeoDataFrame is automatically reprojected to WGS-84 to extract the
    bounding box before tiling.

    Args:
        gdf:     GeoDataFrame with building geometries.
        zoom:    Google Maps zoom level.
        size:    Tile pixel size (pixels).
        overlap: Tile overlap fraction.
        delay:   Seconds between API calls.
        api_key: Override API key.

    Yields:
        (PIL.Image, (min_lon, min_lat, max_lon, max_lat)) for each tile.
    """
    gdf_wgs84 = gdf.to_crs("EPSG:4326")
    min_lon, min_lat, max_lon, max_lat = gdf_wgs84.total_bounds
    print(f"Building bbox: lon=[{min_lon:.5f}, {max_lon:.5f}]  "
          f"lat=[{min_lat:.5f}, {max_lat:.5f}]")
    yield from fetch_tiles_for_bounds(
        min_lon, min_lat, max_lon, max_lat,
        zoom=zoom, size=size, overlap=overlap,
        delay=delay, api_key=api_key,
    )


# CLI.

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch satellite tile(s) from Google Maps Static API")
    parser.add_argument("--lat",  type=float, default=36.9390, help="Center latitude")
    parser.add_argument("--lon",  type=float, default=140.9120, help="Center longitude")
    parser.add_argument("--zoom", type=int,   default=19)
    parser.add_argument("--size", type=int,   default=640)
    parser.add_argument("--out",  default="satellite.png", help="Output image path")
    args = parser.parse_args()

    img, bounds = fetch_satellite(args.lat, args.lon, zoom=args.zoom, size=args.size)
    img.save(args.out)
    print(f"Saved {args.out}  bounds={[round(b, 6) for b in bounds]}")
