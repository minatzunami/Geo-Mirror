import React, { useCallback, useEffect, useMemo, useRef, useState, useImperativeHandle, forwardRef } from "react";
import { importLibrary, setOptions } from "@googlemaps/js-api-loader";

// Onahama, Japan
const DEFAULT_POS = { lat: 36.95, lng: 140.9 };
const DEFAULT_DATASET_ZOOM = 16;
const DATASET_ZOOM_OVERRIDES = {
  // 5540_onahama_修復+階数+高さ差_沿岸
  "4231994558154d3928275c0cfa14d121081edeb16c04b743a8dd847681e8a93c": 15,
  // antarctica-260406-free.shp
  "305679fd613266dc97d08af712c1960342a33254712a278121083ab8735d0fd4": 6,
};

let optionsSet = false;

function getFeatures(geojson) {
  if (!geojson) return [];
  if (geojson.type === "FeatureCollection" && Array.isArray(geojson.features)) {
    return geojson.features;
  }
  if (geojson.type === "Feature") {
    return [geojson];
  }
  return [];
}

function geojsonFeatureToGoogleCoords(feature) {
  if (!feature?.geometry || feature.geometry.type !== "Polygon") {
    return [];
  }

  const ring = feature.geometry.coordinates?.[0] ?? [];
  return ring.map(([lng, lat]) => ({ lat, lng }));
}

function coordsCenter(coords) {
  if (!coords || coords.length === 0 || !window.google?.maps) return null;

  const bounds = new window.google.maps.LatLngBounds();
  coords.forEach((coord) => bounds.extend(coord));

  if (bounds.isEmpty()) return null;
  return bounds.getCenter().toJSON();
}

function boundsFromCoords(coordGroups) {
  if (!window.google?.maps) return null;
  const bounds = new window.google.maps.LatLngBounds();
  let hasPoint = false;
  (Array.isArray(coordGroups) ? coordGroups : []).forEach((coords) => {
    (Array.isArray(coords) ? coords : []).forEach((coord) => {
      const lat = Number(coord?.lat);
      const lng = Number(coord?.lng);
      if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;
      bounds.extend({ lat, lng });
      hasPoint = true;
    });
  });
  if (!hasPoint || bounds.isEmpty()) return null;
  return bounds;
}

export default forwardRef(function MapView({
  segmentGeoJson,
  setSegmentGeoJson,
  highlightedBuildings = [],
  batchPolygonView = "segmentation",
  activeDatasetKey = null,
  mapCenter = null,
  uploadedBuildingsGeoJson = null,
  onToggleFullscreen,
  isFullscreen = false,
}, ref) {
  const mapDivRef = useRef(null);
  const mapRef = useRef(null);
  const markerRef = useRef(null);
  const activeDatasetKeyRef = useRef(activeDatasetKey);
  const segmentPolygonRefs = useRef([]);
  const filteredPolygonRefs = useRef([]);
  const segmentRequestAbortRef = useRef(null);
  const modalMapDivRef = useRef(null);
  const modalMapRef = useRef(null);
  const modalMapPolygonRefs = useRef([]);
  const datasetZoomByKeyRef = useRef({});

  const [status, setStatus] = useState("loading");
  const [selectedPolygon, setSelectedPolygon] = useState(null);
  const [showModal, setShowModal] = useState(false);
  const [viewMode, setViewMode] = useState("satellite");
  const [labelsEnabled, setLabelsEnabled] = useState(false);
  const [terrainEnabled, setTerrainEnabled] = useState(false);
  const [openDropdown, setOpenDropdown] = useState(null);
  const [satellitePreview, setSatellitePreview] = useState({
    url: null,
    bounds: null,
    width: 640,
    height: 640,
    loading: false,
    error: "",
  });

  const activeMapTypeId =
    viewMode === "satellite"
      ? labelsEnabled
        ? "hybrid"
        : "satellite"
      : terrainEnabled
        ? "terrain"
        : "roadmap";

  useImperativeHandle(ref, () => ({
    runSearch: async (queryText) => {
      try {
        if (!mapRef.current) return;
        const address = queryText.trim();
        if (!address) return;

        const geocoder = new window.google.maps.Geocoder();
        geocoder.geocode({ address }, (results, status) => {
          if (status === "OK" && results[0]) {
            const pos = results[0].geometry.location.toJSON();
            mapRef.current.panTo(pos);
            mapRef.current.setZoom(16);
            markerRef.current?.setVisible(true);
            markerRef.current?.setPosition(pos);
          } else {
            alert("Location not found.");
          }
        });
      } catch (err) {
        console.error("Search error:", err);
      }
    }
  }));

  const clearPolygonRefs = (refs) => {
    refs.current.forEach((poly) => poly.setMap(null));
    refs.current = [];
  };

  const clearModalMapPolygons = () => {
    modalMapPolygonRefs.current.forEach((poly) => poly.setMap(null));
    modalMapPolygonRefs.current = [];
  };

  const addSegmentPolygon = (coords, color, meta = {}) => {
    if (!mapRef.current || !coords || coords.length === 0) return;

    const polygon = new window.google.maps.Polygon({
      paths: coords,
      strokeColor: color,
      strokeOpacity: 0.85,
      strokeWeight: 2,
      fillColor: color,
      fillOpacity: 0.3,
      map: mapRef.current,
    });

    polygon.metadata = {
      coords,
      source: meta.source ?? null,
      areaM2: meta.areaM2 ?? null,
      similarity: meta.similarity ?? null,
      imageUrl: meta.imageUrl ?? null,
      buildingIdx: meta.buildingIdx ?? null,
    };

    polygon.addListener("click", () => {
      const data = polygon.metadata || {};
      setSelectedPolygon({
        coords: data.coords,
        source: data.source,
        areaM2: data.areaM2,
        similarity: data.similarity,
        imageUrl: data.imageUrl,
        buildingIdx: data.buildingIdx,
      });
      setShowModal(true);
    });

    segmentPolygonRefs.current.push(polygon);
  };

  const fetchSegmentByCoords = useCallback(
    async (lat, lng) => {
      try {
        if (segmentRequestAbortRef.current) {
          segmentRequestAbortRef.current.abort();
        }
        const controller = new AbortController();
        segmentRequestAbortRef.current = controller;

        const params = new URLSearchParams({
          latitude: String(lat),
          longitude: String(lng),
        });
        const datasetKey = activeDatasetKeyRef.current;
        if (datasetKey) {
          params.set("dataset_key", String(datasetKey));
        }
        const resp = await fetch(
          `/api/segment/byCoords?${params.toString()}`,
          { signal: controller.signal, cache: "no-store" }
        );

        if (!resp.ok) {
          const errText = await resp.text();
          throw new Error(`Segment byCoords failed: ${errText}`);
        }

        const data = await resp.json();
        if (!controller.signal.aborted) {
          setSegmentGeoJson?.(data);
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        console.error("Error fetching /api/segment/byCoords:", err);
      }
    },
    [setSegmentGeoJson]
  );

  useEffect(() => {
    activeDatasetKeyRef.current = activeDatasetKey;
  }, [activeDatasetKey]);

  useEffect(() => {
    let active = true;

    (async () => {
      try {
        const apiKey = process.env.REACT_APP_GOOGLE_MAPS_API_KEY;
        if (!apiKey) {
          setStatus("missing-key");
          return;
        }

        if (!optionsSet) {
          setOptions({ key: apiKey, version: "weekly" });
          optionsSet = true;
        }

        const { Map } = await importLibrary("maps");

        if (!active || !mapDivRef.current) return;

        if (!mapRef.current) {
          mapRef.current = new Map(mapDivRef.current, {
            center: DEFAULT_POS,
            zoom: DEFAULT_DATASET_ZOOM,
            mapTypeId: activeMapTypeId,
            tilt: 0,
            heading: 0,
            rotateControl: false,
            streetViewControl: true,
            mapTypeControl: false,
            fullscreenControl: false,
            clickableIcons: false,

            mapTypeControlOptions: {
              position: window.google.maps.ControlPosition.TOP_RIGHT,
              style: window.google.maps.MapTypeControlStyle.DEFAULT,
            },
            fullscreenControlOptions: {
              position: window.google.maps.ControlPosition.TOP_RIGHT,
            },
          });

          const streetView = mapRef.current.getStreetView();
          streetView.setOptions({
            addressControl: true,
            addressControlOptions: {
              position: window.google.maps.ControlPosition.RIGHT_BOTTOM,
            },
          });

          markerRef.current = new window.google.maps.Marker({
            position: DEFAULT_POS,
            map: mapRef.current,
            visible: false,
          });

          mapRef.current.addListener("click", (e) => {
            const pos = e.latLng?.toJSON?.();
            if (!pos) return;

            markerRef.current?.setVisible(true);
            markerRef.current?.setPosition(pos);
            void fetchSegmentByCoords(pos.lat, pos.lng);
          });

          // Keep map in strict top-down view.
          mapRef.current.addListener("tilt_changed", () => {
            if (mapRef.current && mapRef.current.getTilt() !== 0) {
              mapRef.current.setTilt(0);
            }
          });
          mapRef.current.addListener("heading_changed", () => {
            if (mapRef.current && mapRef.current.getHeading() !== 0) {
              mapRef.current.setHeading(0);
            }
          });
        }

        mapRef.current.setTilt(0);
        mapRef.current.setHeading(0);
        setStatus("ready");
      } catch (err) {
        console.error("Google Maps init error:", err);
        setStatus("error");
      }
    })();

    return () => {
      active = false;
    };
  }, [fetchSegmentByCoords, activeMapTypeId]);

  useEffect(() => {
    if (!mapRef.current) return;
    mapRef.current.setMapTypeId(activeMapTypeId);
  }, [activeMapTypeId]);

  useEffect(() => {
    if (status !== "ready" || !mapRef.current || !mapCenter) return;

    const lat = Number(mapCenter?.lat);
    const lng = Number(mapCenter?.lng ?? mapCenter?.lon);
    if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;

    const center = { lat, lng };
    markerRef.current?.setVisible(true);
    mapRef.current.panTo(center);
    const cachedZoom = activeDatasetKey ? datasetZoomByKeyRef.current[activeDatasetKey] : null;
    const overrideZoom = activeDatasetKey ? DATASET_ZOOM_OVERRIDES[activeDatasetKey] : null;
    mapRef.current.setZoom(
      Number.isFinite(overrideZoom)
        ? overrideZoom
        : (Number.isFinite(cachedZoom) ? cachedZoom : DEFAULT_DATASET_ZOOM)
    );
    markerRef.current?.setPosition(center);
  }, [mapCenter, status, activeDatasetKey]);

  useEffect(() => {
    if (status !== "ready" || !mapRef.current || !activeDatasetKey || !uploadedBuildingsGeoJson) return;
    if (!window.google?.maps) return;
    const overrideZoom = DATASET_ZOOM_OVERRIDES[activeDatasetKey];
    if (Number.isFinite(overrideZoom)) {
      datasetZoomByKeyRef.current[activeDatasetKey] = overrideZoom;
      return;
    }
    if (Number.isFinite(datasetZoomByKeyRef.current[activeDatasetKey])) return;

    const features = getFeatures(uploadedBuildingsGeoJson);
    if (features.length === 0) return;

    const bounds = new window.google.maps.LatLngBounds();
    let pointCount = 0;

    const pushRing = (ring) => {
      if (!Array.isArray(ring)) return;
      ring.forEach((coord) => {
        if (!Array.isArray(coord) || coord.length < 2) return;
        const lng = Number(coord[0]);
        const lat = Number(coord[1]);
        if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;
        bounds.extend({ lat, lng });
        pointCount += 1;
      });
    };

    features.forEach((feature) => {
      const geom = feature?.geometry;
      if (!geom) return;
      if (geom.type === "Polygon") {
        pushRing(geom.coordinates?.[0] || []);
      } else if (geom.type === "MultiPolygon") {
        (geom.coordinates || []).forEach((poly) => pushRing(poly?.[0] || []));
      }
    });

    if (pointCount === 0 || bounds.isEmpty()) return;

    mapRef.current.fitBounds(bounds);
    const fittedZoom = mapRef.current.getZoom();
    if (Number.isFinite(fittedZoom)) {
      const clamped = Math.max(13, Math.min(20, fittedZoom));
      datasetZoomByKeyRef.current[activeDatasetKey] = clamped;
      mapRef.current.setZoom(clamped);
    }
  }, [status, activeDatasetKey, uploadedBuildingsGeoJson]);

  useEffect(() => {
    if (!markerRef.current) return;
    if (!activeDatasetKey) {
      markerRef.current.setVisible(false);
      return;
    }
    markerRef.current.setVisible(true);
  }, [activeDatasetKey]);

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key !== "Escape") return;
      markerRef.current?.setVisible(false);
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, []);

  // To zoom in to building center after shapefile upload 
  useEffect(() => {
    if (status !== "ready" || !mapRef.current) return;

    clearPolygonRefs(segmentPolygonRefs);

    const features = getFeatures(segmentGeoJson);
    if (features.length === 0) return;

    const bounds = new window.google.maps.LatLngBounds();
    let snappedCenter = null;

    features.forEach((feature) => {
      const coords = geojsonFeatureToGoogleCoords(feature);
      if (coords.length === 0) return;

      const source = feature?.properties?.source;
      const color = source === "shapefile" ? "#2563eb" : "#f97316";

      addSegmentPolygon(coords, color, {
        source,
        areaM2: feature?.properties?.area_m2 ?? null,
        similarity:
          source === "satellite_segmentation"
            ? feature?.properties?.sam_score ?? null
            : segmentGeoJson?.metrics?.iou ?? null,
        imageUrl: feature?.properties?.image_url ?? null,
        buildingIdx: feature?.properties?.building_idx ?? null,
      });

      if (source === "shapefile" && snappedCenter === null) {
        snappedCenter = coordsCenter(coords);
      }

      coords.forEach((coord) => bounds.extend(coord));
    });

    // Move marker to snapped building center when backend picks nearest building.
    if (snappedCenter) {
      markerRef.current?.setVisible(true);
      markerRef.current?.setPosition(snappedCenter);
      mapRef.current.panTo(snappedCenter);
    }
  }, [segmentGeoJson, status]);

  useEffect(() => {
    if (status !== "ready" || !mapRef.current) return;
  
    clearPolygonRefs(filteredPolygonRefs);
  
    highlightedBuildings.forEach((building) => {
      const selectedCoords =
        batchPolygonView === "shapefile"
          ? (building.shapefileCoords || building.coords || [])
          : (building.segmentationCoords || building.coords || []);
      if (!Array.isArray(selectedCoords) || selectedCoords.length === 0) return;

      let color = "#2563eb";
  
      if (building.roofColor) {
        color = building.roofColor;
      } else if (building.type === "nearWater") {
        color = "#2563eb";
      } else if (building.type === "nearGreens") {
        color = "#16a34a";
      }
  
      const polygon = new window.google.maps.Polygon({
        paths: selectedCoords,
        strokeColor: color,
        strokeOpacity: 1,
        strokeWeight: 2,
        fillColor: color,
        fillOpacity: 0.35,
        map: mapRef.current,
        clickable: false,
      });
  
      filteredPolygonRefs.current.push(polygon);
    });
  }, [highlightedBuildings, status, batchPolygonView]);

  const modalComparisonData = useMemo(() => {
    const features = getFeatures(segmentGeoJson);
    let shapefileCoords = [];
    let segmentationCoords = [];
    let buildingIdx = null;
    features.forEach((feature) => {
      const src = feature?.properties?.source;
      const coords = geojsonFeatureToGoogleCoords(feature);
      if (coords.length === 0) return;
      if (src === "shapefile") {
        shapefileCoords = coords;
        buildingIdx = feature?.properties?.building_idx ?? buildingIdx;
      } else if (src === "satellite_segmentation") {
        segmentationCoords = coords;
        buildingIdx = feature?.properties?.building_idx ?? buildingIdx;
      }
    });
    return {
      shapefileCoords,
      segmentationCoords,
      buildingIdx,
      iou: segmentGeoJson?.metrics?.iou ?? null,
    };
  }, [segmentGeoJson]);

  useEffect(() => {
    if (!showModal || !window.google?.maps || !modalMapDivRef.current) return;

    const buildingBounds = boundsFromCoords([
      modalComparisonData.shapefileCoords,
      modalComparisonData.segmentationCoords,
    ]);
    const imageBounds = satellitePreview.bounds
      ? new window.google.maps.LatLngBounds(
          { lat: satellitePreview.bounds.minLat, lng: satellitePreview.bounds.minLon },
          { lat: satellitePreview.bounds.maxLat, lng: satellitePreview.bounds.maxLon },
        )
      : null;
    const focusBounds = buildingBounds || imageBounds;

    const center =
      (focusBounds ? focusBounds.getCenter().toJSON() : null) ||
      coordsCenter(modalComparisonData.shapefileCoords) ||
      coordsCenter(modalComparisonData.segmentationCoords) ||
      null;
    if (!center) return;

    const mapDiv = modalMapDivRef.current;
    const needsNewMap =
      !modalMapRef.current ||
      (typeof modalMapRef.current.getDiv === "function" &&
        modalMapRef.current.getDiv() !== mapDiv);

    if (needsNewMap) {
      modalMapRef.current = new window.google.maps.Map(modalMapDivRef.current, {
        center,
        zoom: 20,
        mapTypeId: "roadmap",
        disableDefaultUI: true,
        clickableIcons: false,
        gestureHandling: "none",
      });
    } else {
      modalMapRef.current.setCenter(center);
      modalMapRef.current.setZoom(20);
      modalMapRef.current.setMapTypeId("roadmap");
    }

    clearModalMapPolygons();

    if (focusBounds) {
      modalMapRef.current.fitBounds(focusBounds, 20);
      if (buildingBounds) {
        const fitted = modalMapRef.current.getZoom();
        if (Number.isFinite(fitted)) {
          modalMapRef.current.setZoom(Math.min(21, fitted + 2));
        }
      }
    }

    // Ensure map renders correctly after modal mount/layout.
    window.setTimeout(() => {
      if (!modalMapRef.current) return;
      window.google.maps.event.trigger(modalMapRef.current, "resize");
      if (focusBounds) {
        modalMapRef.current.fitBounds(focusBounds, 20);
        if (buildingBounds) {
          const fitted = modalMapRef.current.getZoom();
          if (Number.isFinite(fitted)) {
            modalMapRef.current.setZoom(Math.min(21, fitted + 2));
          }
        }
      } else {
        modalMapRef.current.setCenter(center);
      }
    }, 0);
  }, [showModal, modalComparisonData, satellitePreview.bounds]);

  useEffect(() => {
    if (showModal) return;
    clearModalMapPolygons();
    modalMapRef.current = null;
    setSatellitePreview((prev) => {
      if (prev.url) URL.revokeObjectURL(prev.url);
      return {
        ...prev,
        url: null,
        bounds: null,
        loading: false,
        error: "",
      };
    });
  }, [showModal]);

  useEffect(() => {
    if (!showModal) return;
    const idx = Number(selectedPolygon?.buildingIdx ?? modalComparisonData.buildingIdx);
    if (!Number.isFinite(idx)) return;

    const controller = new AbortController();
    let active = true;
    let newUrl = null;

    const parseBounds = (value) => {
      if (!value) return null;
      const parts = value.split(",").map((x) => Number(x.trim()));
      if (parts.length !== 4 || parts.some((x) => !Number.isFinite(x))) return null;
      return {
        minLon: parts[0],
        minLat: parts[1],
        maxLon: parts[2],
        maxLat: parts[3],
      };
    };

    const loadSatellitePreview = async () => {
      try {
        setSatellitePreview((prev) => ({ ...prev, loading: true, error: "" }));
        const params = new URLSearchParams({ building_idx: String(idx) });
        if (activeDatasetKeyRef.current) {
          params.set("dataset_key", String(activeDatasetKeyRef.current));
        }
        const resp = await fetch(`/api/image?${params.toString()}`, {
          signal: controller.signal,
          cache: "no-store",
        });
        if (!resp.ok) {
          const text = await resp.text();
          throw new Error(`Failed to load satellite view: ${resp.status} ${text}`);
        }
        const bounds = parseBounds(resp.headers.get("X-Bounds"));
        const blob = await resp.blob();
        newUrl = URL.createObjectURL(blob);

        if (!active) {
          URL.revokeObjectURL(newUrl);
          return;
        }

        setSatellitePreview((prev) => {
          if (prev.url) URL.revokeObjectURL(prev.url);
          return {
            ...prev,
            url: newUrl,
            bounds,
            loading: false,
            error: "",
          };
        });
      } catch (error) {
        if (error?.name === "AbortError") return;
        if (!active) return;
        setSatellitePreview((prev) => ({
          ...prev,
          loading: false,
          error: String(error?.message || "Failed to load satellite preview."),
        }));
      }
    };

    void loadSatellitePreview();
    return () => {
      active = false;
      controller.abort();
    };
  }, [showModal, selectedPolygon?.buildingIdx, modalComparisonData.buildingIdx]);

  const polygonPointsForImage = (coords) => {
    const bounds = satellitePreview.bounds;
    const width = Number(satellitePreview.width || 640);
    const height = Number(satellitePreview.height || 640);
    if (!bounds || !coords || coords.length === 0) return "";
    const lonRange = bounds.maxLon - bounds.minLon;
    const latRange = bounds.maxLat - bounds.minLat;
    if (lonRange <= 0 || latRange <= 0) return "";

    return coords
      .map((coord) => {
        const lat = Number(coord?.lat);
        const lng = Number(coord?.lng);
        if (!Number.isFinite(lat) || !Number.isFinite(lng)) return null;
        const x = ((lng - bounds.minLon) / lonRange) * width;
        const y = ((bounds.maxLat - lat) / latRange) * height;
        return `${x},${y}`;
      })
      .filter(Boolean)
      .join(" ");
  };

  const renderSegmentedSatellitePanel = (title, coords, color, emptyOverlayLabel) => {
    const points = polygonPointsForImage(coords);
    return (
      <div
        style={{
          border: "1px solid #e5e7eb",
          borderRadius: 10,
          overflow: "hidden",
          background: "#fff",
          display: "flex",
          flexDirection: "column",
        }}
      >
        <div style={{ padding: "8px 10px", borderBottom: "1px solid #e5e7eb", fontWeight: 600, fontSize: 13 }}>
          {title}
        </div>
        <div style={{ flex: 1, background: "#f3f4f6", position: "relative" }}>
          {satellitePreview.loading && (
            <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 13 }}>
              Loading...
            </div>
          )}
          {!satellitePreview.loading && satellitePreview.url && (
            <svg
              viewBox={`0 0 ${satellitePreview.width} ${satellitePreview.height}`}
              width="100%"
              height="100%"
              preserveAspectRatio="xMidYMid meet"
            >
              <image
                href={satellitePreview.url}
                x="0"
                y="0"
                width={satellitePreview.width}
                height={satellitePreview.height}
                preserveAspectRatio="none"
              />
              {points && (
                <polygon
                  points={points}
                  fill={`${color}55`}
                  stroke={color}
                  strokeWidth="2"
                />
              )}
            </svg>
          )}
          {!satellitePreview.loading && satellitePreview.url && !points && (
            <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 13, color: "#4b5563" }}>
              {emptyOverlayLabel}
            </div>
          )}
          {!satellitePreview.loading && !satellitePreview.url && (
            <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 13 }}>
              {satellitePreview.error || "No satellite preview available"}
            </div>
          )}
        </div>
      </div>
    );
  };

  const handleModeClick = (mode) => {
    setViewMode(mode);
    setOpenDropdown((prev) => (prev === mode ? null : mode));
  };

  if (status === "missing-key") {
    return (
      <div style={{ padding: 12 }}>
        Missing <code>REACT_APP_GOOGLE_MAPS_API_KEY</code> in <code>frontend/.env</code>
      </div>
    );
  }

  if (status === "error") {
    return (
      <div style={{ padding: 12 }}>
        Map failed to load. Check DevTools Console for the exact error.
      </div>
    );
  }

  return (
    <div style={{ width: "100%", height: "100%", position: "relative" }}>
      <div ref={mapDivRef} style={{ width: "100%", height: "100%" }} />

      <div
        style={{
          position: "absolute",
          top: 16,
          right: 16,
          zIndex: 15,
          display: "flex",
          alignItems: "center",
          gap: 8,
        }}
      >
        <div
          style={{
            position: "relative",
            display: "flex",
            alignItems: "stretch",
            overflow: "visible",
          }}
        >
          <div
            style={{
              background: "#fff",
              borderRadius: 2,
              boxShadow: "0 1px 4px rgba(0, 0, 0, 0.3)",
              overflow: "hidden",
              display: "flex",
              alignItems: "stretch",
            }}
          >
            <button
              type="button"
              onClick={() => handleModeClick("map")}
              style={{
                minWidth: 72,
                height: 42,
                border: 0,
                borderRight: "1px solid #e0e0e0",
                background: "#fff",
                color: viewMode === "map" ? "#202124" : "#5f6368",
                fontSize: 15,
                fontWeight: viewMode === "map" ? 700 : 500,
                cursor: "pointer",
                padding: "0 18px",
              }}
            >
              Map
            </button>
            <button
              type="button"
              onClick={() => handleModeClick("satellite")}
              style={{
                minWidth: 102,
                height: 42,
                border: 0,
                background: "#fff",
                color: viewMode === "satellite" ? "#202124" : "#5f6368",
                fontSize: 15,
                fontWeight: viewMode === "satellite" ? 700 : 500,
                cursor: "pointer",
                padding: "0 18px",
              }}
            >
              Satellite
            </button>
          </div>
          {openDropdown && (
            <div
              style={{
                position: "absolute",
                top: "calc(100% + 8px)",
                left: openDropdown === "map" ? 0 : 72,
                minWidth: openDropdown === "map" ? 102 : 116,
                padding: "10px 12px",
                borderRadius: 2,
                background: "#fff",
                boxShadow: "0 1px 4px rgba(0, 0, 0, 0.3)",
              }}
            >
              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  color: "#202124",
                  fontSize: 14,
                  cursor: "pointer",
                  userSelect: "none",
                  whiteSpace: "nowrap",
                }}
              >
                <input
                  type="checkbox"
                  checked={openDropdown === "satellite" ? labelsEnabled : terrainEnabled}
                  onChange={(e) => {
                    if (openDropdown === "satellite") {
                      setLabelsEnabled(e.target.checked);
                    } else {
                      setTerrainEnabled(e.target.checked);
                    }
                  }}
                  style={{ margin: 0, width: 16, height: 16 }}
                />
                {openDropdown === "satellite" ? "Labels" : "Terrain"}
              </label>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleFullscreen}
          style={{
            width: 42,
            height: 42,
            padding: 0,
            borderRadius: 2,
            border: 0,
            background: "#fff",
            boxShadow: "0 1px 4px rgba(0, 0, 0, 0.3)",
            cursor: "pointer",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
          }}
          title="Toggle fullscreen"
          aria-label="Toggle fullscreen"
        >
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            aria-hidden="true"
            style={{ display: "block" }}
          >
            <path
              d="M7 3H3v4M17 3h4v4M21 17v4h-4M7 21H3v-4"
              fill="none"
              stroke="#5f6368"
              strokeWidth="2"
              strokeLinecap="square"
            />
          </svg>
        </button>
      </div>

      {showModal && (
        <div
          style={{
            position: "absolute",
            top: "50%",
            left: "50%",
            transform: "translate(-50%, -50%)",
            width: "min(86vw, 650px)",
            height: "min(84vh, 640px)",
            maxWidth: "95vw",
            maxHeight: "95vh",
            background: "white",
            zIndex: 20,
            borderRadius: 12,
            boxShadow: "0 10px 30px rgba(0,0,0,0.3)",
            display: "flex",
            flexDirection: "column",
            overflow: "hidden",
          }}
        >
          <div style={{ padding: 10, textAlign: "right", borderBottom: "1px solid #e5e7eb" }}>
            <button onClick={() => setShowModal(false)}>Close</button>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gridTemplateRows: "1fr 1fr", gap: 12, flex: 1, padding: 12, overflow: "hidden" }}>
            <div
              style={{
                border: "1px solid #e5e7eb",
                borderRadius: 10,
                display: "flex",
                flexDirection: "column",
                overflow: "hidden",
              }}
            >
              <div style={{ padding: "8px 10px", borderBottom: "1px solid #e5e7eb", fontWeight: 600, fontSize: 13 }}>
                Map View
              </div>
              <div ref={modalMapDivRef} style={{ flex: 1, minHeight: 220 }} />
            </div>

            <div
              style={{
                border: "1px solid #e5e7eb",
                borderRadius: 10,
                display: "flex",
                flexDirection: "column",
                overflow: "hidden",
              }}
            >
              <div style={{ padding: "8px 10px", borderBottom: "1px solid #e5e7eb", fontWeight: 600, fontSize: 13 }}>
                Satellite View
              </div>
              <div style={{ flex: 1, minHeight: 220, background: "#f3f4f6", display: "flex", alignItems: "center", justifyContent: "center" }}>
                {satellitePreview.loading && <div style={{ fontSize: 13 }}>Loading...</div>}
                {!satellitePreview.loading && satellitePreview.url && (
                  <svg
                    viewBox={`0 0 ${satellitePreview.width} ${satellitePreview.height}`}
                    width="100%"
                    height="100%"
                    preserveAspectRatio="xMidYMid meet"
                  >
                    <image
                      href={satellitePreview.url}
                      x="0"
                      y="0"
                      width={satellitePreview.width}
                      height={satellitePreview.height}
                      preserveAspectRatio="none"
                    />
                  </svg>
                )}
                {!satellitePreview.loading && !satellitePreview.url && (
                  <div style={{ fontSize: 13 }}>{satellitePreview.error || "No image available"}</div>
                )}
              </div>
            </div>

            {renderSegmentedSatellitePanel(
              "Segmented Satellite by Shapefile",
              modalComparisonData.shapefileCoords,
              "#2563eb",
              "No shapefile polygon available",
            )}
            {renderSegmentedSatellitePanel(
              "Segmented Satellite by Segmenter",
              modalComparisonData.segmentationCoords,
              "#f97316",
              "No segmentation polygon available",
            )}
          </div>

          <div
            style={{
              padding: 12,
              borderTop: "1px solid #ddd",
              textAlign: "center",
              fontWeight: "bold",
            }}
          >
            Similarity Score (IoU):{" "}
            {modalComparisonData.iou != null && Number.isFinite(Number(modalComparisonData.iou))
              ? Number(modalComparisonData.iou).toFixed(3)
              : "N/A"}
          </div>
        </div>
      )}
    </div>
  );
});
