"""Manual test script for polygon polygon comparison helpers."""

import json
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from shapely.plotting import plot_polygon

from .polygon_generator import compare_polygons, to_geojson


# Visualization helper.

def plot_result(result, title: str) -> None:
    """Plot all 5 polygons from a PolygonComparison on one axes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=14)

    # Left: original two polygons
    ax = axes[0]
    ax.set_title("Input polygons")
    plot_polygon(result.poly1, ax=ax, color="blue",   alpha=0.3, label="Poly 1")
    plot_polygon(result.poly2, ax=ax, color="yellow", alpha=0.3, label="Poly 2")
    ax.legend()
    ax.set_aspect("equal")

    # Right: three derived regions
    ax = axes[1]
    ax.set_title(f"Comparison  (IoU={result.iou:.3f})")
    if result.intersection and not result.intersection.is_empty:
        plot_polygon(result.intersection, ax=ax, color="green",  alpha=0.5, label="Intersection")
    if result.poly1_only and not result.poly1_only.is_empty:
        plot_polygon(result.poly1_only,   ax=ax, color="orange", alpha=0.5, label="Poly1 only")
    if result.poly2_only and not result.poly2_only.is_empty:
        plot_polygon(result.poly2_only,   ax=ax, color="red",    alpha=0.5, label="Poly2 only")
    ax.legend()
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


def print_result(result, label: str) -> None:
    """Print a summary of the PolygonComparison."""
    print(f"\n{'='*52}")
    print(f"TEST: {label}")
    print(f"{'='*52}")
    print(f"  IoU          : {result.iou:.3f}")

    for name, poly in [
        ("intersection", result.intersection),
        ("poly1_only",   result.poly1_only),
        ("poly2_only",   result.poly2_only),
    ]:
        if poly and not poly.is_empty:
            print(f"  {name:<14}: {len(list(poly.exterior.coords))-1} vertices  "
                  f"area={poly.area:.4f}")
        else:
            print(f"  {name:<14}: (empty)")


# Test cases.

def test_partial_overlap():
    """Two rectangles that partially overlap."""
    poly1 = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])   # left square
    poly2 = Polygon([(2, 0), (6, 0), (6, 4), (2, 4)])   # right square, overlaps in middle

    result = compare_polygons(poly1, poly2)
    print_result(result, "Partial overlap")
    plot_result(result, "Test 1 — Partial overlap")

    # Expected: intersection is a 2x4 rectangle, each poly has a 2x4 only region
    assert result.intersection is not None, "Should have intersection"
    assert result.poly1_only   is not None, "Poly1 should have unique area"
    assert result.poly2_only   is not None, "Poly2 should have unique area"
    assert abs(result.iou - (8/24)) < 0.001, f"IoU should be 8/24 ≈ 0.333, got {result.iou:.3f}"
    print("  ✓ PASSED")


def test_full_containment():
    """One polygon completely inside the other."""
    poly1 = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])  # big square
    poly2 = Polygon([(3, 3), (7,  3), (7,  7),  (3,  7)])  # small square inside

    result = compare_polygons(poly1, poly2)
    print_result(result, "Full containment (poly2 inside poly1)")
    plot_result(result, "Test 2 — Full containment")

    # Expected: intersection == poly2, poly1_only is the ring around poly2, poly2_only is empty
    assert result.intersection is not None, "Should have intersection"
    assert result.poly1_only   is not None, "Poly1 should have unique area (ring around poly2)"
    assert result.poly2_only   is None,     "Poly2 should have no unique area"
    print("  ✓ PASSED")


def test_no_overlap():
    """Two polygons that don't touch at all."""
    poly1 = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])   # left
    poly2 = Polygon([(5, 0), (7, 0), (7, 2), (5, 2)])   # right, far away

    result = compare_polygons(poly1, poly2)
    print_result(result, "No overlap")
    plot_result(result, "Test 3 — No overlap")

    # Expected: no intersection, each poly is entirely its own
    assert result.intersection is None,     "Should have no intersection"
    assert result.poly1_only   is not None, "Poly1 should be entirely unique"
    assert result.poly2_only   is not None, "Poly2 should be entirely unique"
    assert result.iou == 0.0,               f"IoU should be 0.0, got {result.iou}"
    print("  ✓ PASSED")


def test_geojson_output():
    """Test GeoJSON conversion."""
    poly1 = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
    poly2 = Polygon([(2, 0), (6, 0), (6, 4), (2, 4)])

    result  = compare_polygons(poly1, poly2)
    geojson = to_geojson(result)

    print(f"\n{'='*52}")
    print("TEST: GeoJSON output")
    print(f"{'='*52}")
    print(json.dumps(geojson, indent=2))
    print("  ✓ PASSED")


# Run all tests.

if __name__ == "__main__":
    print("Running polygon_generator tests...\n")

    test_partial_overlap()
    test_full_containment()
    test_no_overlap()
    test_geojson_output()

    print(f"\n{'='*52}")
    print("All tests passed.")
