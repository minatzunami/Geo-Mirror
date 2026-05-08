import React, { useState, useRef, useEffect, useMemo, useCallback } from "react";
import MapView from "./MapView";
import FileUpload from "./FileUpload";
import FilterPanel from "./FilterPanel";
import "./App.css";

const CHANGE_TYPE_COLORS = {
  unmodified: "#22c55e",
  modified: "#f59e0b",
  removed: "#ef4444",
};
const DEFAULT_MAX_DISTANCE_TO_ROAD_M = 500;
const DEFAULT_WATER_RADIUS_M = 60;
const DEFAULT_FOREST_RADIUS_M = 120;

const geometryToCoords = (geometry) => {
  if (!geometry || !geometry.type || !Array.isArray(geometry.coordinates)) return [];
  if (geometry.type === "Polygon") {
    const ring = geometry.coordinates?.[0] || [];
    return ring
      .map((point) => ({ lat: Number(point?.[1]), lng: Number(point?.[0]) }))
      .filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lng));
  }
  if (geometry.type === "MultiPolygon") {
    const firstRing = geometry.coordinates?.[0]?.[0] || [];
    return firstRing
      .map((point) => ({ lat: Number(point?.[1]), lng: Number(point?.[0]) }))
      .filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lng));
  }
  return [];
};

const featuresToCoordsByIndex = (features) => {
  const byIdx = new Map();
  (Array.isArray(features) ? features : []).forEach((feature) => {
    const idx = Number(feature?.properties?.building_idx);
    const coords = geometryToCoords(feature?.geometry);
    if (!Number.isFinite(idx) || coords.length === 0) return;
    const changeType = String(feature?.properties?.change_type || "modified");
    byIdx.set(idx, { coords, changeType });
  });
  return byIdx;
};

export default function App() {
  const [segmentGeoJson, setSegmentGeoJson] = useState(null);
  const [uploadedBuildingsGeoJson, setUploadedBuildingsGeoJson] = useState(null);
  const [mapCenter, setMapCenter] = useState(null);

  const [datasetLabels, setDatasetLabels] = useState(() => {
    const stored = localStorage.getItem("datasetLabels");
    return stored ? JSON.parse(stored) : {};
  });

  const fileUploadRef = useRef();
  const mapRef = useRef();
  const fullscreenRef = useRef(null);

  const [isSidePanelOpen, setIsSidePanelOpen] = useState(true);
  const [, setActiveShapefileName] = useState("");
  const [activeDatasetKey, setActiveDatasetKey] = useState(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [datasetCatalog, setDatasetCatalog] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [deletingDatasetKeys, setDeletingDatasetKeys] = useState(() => new Set());
  const [editingDatasetKey, setEditingDatasetKey] = useState(null);
  const [editingLabelDraft, setEditingLabelDraft] = useState("");
  const historyClickTimerRef = useRef(null);

  const [filters, setFilters] = useState({
    nearWater: false,
    nearGreens: false,
    minAreaSqm: 0,
    maxDistanceToRoad: DEFAULT_MAX_DISTANCE_TO_ROAD_M,
    roofColors: [],
  });

  const [highlightedBuildings, setHighlightedBuildings] = useState([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [batchPolygonView, setBatchPolygonView] = useState("segmentation");
  const [filterError, setFilterError] = useState("");

  const isFilterActive = useMemo(() => {
    return (
      filters.nearWater ||
      filters.nearGreens ||
      Number(filters.minAreaSqm) > 0 ||
      Number(filters.maxDistanceToRoad) < DEFAULT_MAX_DISTANCE_TO_ROAD_M ||
      (Array.isArray(filters.roofColors) && filters.roofColors.length > 0)
    );
  }, [filters]);

  useEffect(() => {
    localStorage.setItem("datasetLabels", JSON.stringify(datasetLabels));
  }, [datasetLabels]);

  useEffect(() => {
    return () => {
      if (historyClickTimerRef.current) {
        window.clearTimeout(historyClickTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!activeDatasetKey) return;
    if (isFilterActive) return;

    const controller = new AbortController();
    let mounted = true;

    const loadBatchView = async () => {
      try {
        const params = new URLSearchParams({
          dataset_key: String(activeDatasetKey),
          source: String(batchPolygonView),
        });
        const resp = await fetch(`/api/segment/batch/view?${params.toString()}`, {
          signal: controller.signal,
          cache: "no-store",
        });

        if (resp.status === 404 || resp.status === 409) {
          return;
        }
        if (!resp.ok) {
          const errText = await resp.text();
          throw new Error(`Batch view fetch failed: ${resp.status} ${errText}`);
        }

        const data = await resp.json();
        const features = Array.isArray(data?.features) ? data.features : [];
        const overlays = features.map((feature) => {
          const coords = geometryToCoords(feature?.geometry);
          const changeType = feature?.properties?.change_type || "modified";
          return {
            id: `view_${feature?.properties?.building_idx}`,
            coords,
            roofColor: CHANGE_TYPE_COLORS[changeType] || CHANGE_TYPE_COLORS.modified,
            type: `batch_${changeType}`,
            buildingIdx: Number(feature?.properties?.building_idx),
            changeType,
          };
        }).filter((x) => x.coords.length > 0);

        if (mounted) {
          setHighlightedBuildings(overlays);
        }
      } catch (error) {
        if (error?.name === "AbortError") return;
        console.error(error);
      }
    };

    void loadBatchView();
    return () => {
      mounted = false;
      controller.abort();
    };
  }, [activeDatasetKey, batchPolygonView, isFilterActive, setHighlightedBuildings]);

  useEffect(() => {
    if (!activeDatasetKey) return;
    if (!isFilterActive) {
      setFilterError("");
      return;
    }

    const controller = new AbortController();
    let mounted = true;
    const sleep = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms));

    const loadFilteredBuildings = async () => {
      try {
        const params = new URLSearchParams();
        params.set("dataset_key", String(activeDatasetKey));

        if (Number(filters.minAreaSqm) > 0) {
          params.set("area_min_m2", String(Number(filters.minAreaSqm)));
        }
        if (Number(filters.maxDistanceToRoad) < DEFAULT_MAX_DISTANCE_TO_ROAD_M) {
          params.set("near_road_min", "0");
          params.set("near_road_max", String(Number(filters.maxDistanceToRoad)));
        }
        if (filters.nearWater) {
          params.set("near_water_min", "0");
          params.set("near_water_max", String(DEFAULT_WATER_RADIUS_M));
        }
        if (filters.nearGreens) {
          params.set("near_forest_min", "0");
          params.set("near_forest_max", String(DEFAULT_FOREST_RADIUS_M));
        }
        if (Array.isArray(filters.roofColors) && filters.roofColors.length > 0) {
          params.set("roof_colors", filters.roofColors.join(","));
        }
        const url = `/api/filter-buildings?${params.toString()}`;
        let resp = null;
        const maxAttempts = 8;

        for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
          resp = await fetch(url, { signal: controller.signal, cache: "no-store" });
          if (resp.ok) break;

          // Dataset may still be activating in backend state; retry shortly.
          if ((resp.status === 404 || resp.status === 409) && attempt < maxAttempts) {
            await sleep(400);
            continue;
          }
          break;
        }

        if (!resp || !resp.ok) {
          const errText = resp ? await resp.text() : "No response from backend";
          throw new Error(`Filter fetch failed: ${resp?.status ?? "?"} ${errText}`);
        }

        const payload = await resp.json();
        const buildings = payload?.buildings && typeof payload.buildings === "object"
          ? payload.buildings
          : {};

        const batchParams = new URLSearchParams({
          dataset_key: String(activeDatasetKey),
        });

        let segmentationByIdx = new Map();
        let shapefileByIdx = new Map();

        try {
          const [segResp, shpResp] = await Promise.all([
            fetch(
              `/api/segment/batch/view?${batchParams.toString()}&source=segmentation`,
              { signal: controller.signal, cache: "no-store" },
            ),
            fetch(
              `/api/segment/batch/view?${batchParams.toString()}&source=shapefile`,
              { signal: controller.signal, cache: "no-store" },
            ),
          ]);

          if (segResp.ok) {
            const segData = await segResp.json();
            segmentationByIdx = featuresToCoordsByIndex(segData?.features);
          }
          if (shpResp.ok) {
            const shpData = await shpResp.json();
            shapefileByIdx = featuresToCoordsByIndex(shpData?.features);
          }
        } catch (cacheError) {
          if (cacheError?.name !== "AbortError") {
            console.warn("Batch view cache enrichment unavailable:", cacheError);
          }
        }

        const overlays = Object.entries(buildings)
          .map(([buildingId, feature]) => {
            const idx = Number(feature?.properties?.building_idx ?? buildingId);
            if (!Number.isFinite(idx)) return null;
            const filterShapeCoords = geometryToCoords(feature?.geometry);
            const shapefileMeta = shapefileByIdx.get(idx);
            const segmentationMeta = segmentationByIdx.get(idx);
            const shapefileCoords = shapefileMeta?.coords || filterShapeCoords;
            const segmentationCoords = segmentationMeta?.coords || [];
            const coords = segmentationCoords.length > 0 ? segmentationCoords : shapefileCoords;
            if (coords.length === 0) return null;
            const changeType = segmentationMeta?.changeType || shapefileMeta?.changeType || "modified";
            return {
              id: `filter_${buildingId}`,
              buildingIdx: idx,
              coords,
              shapefileCoords,
              segmentationCoords: segmentationCoords.length > 0 ? segmentationCoords : coords,
              roofColor: CHANGE_TYPE_COLORS[changeType] || CHANGE_TYPE_COLORS.modified,
              type: "filter_result",
              changeType,
            };
          })
          .filter(Boolean);

        if (mounted) {
          setFilterError("");
          setHighlightedBuildings(overlays);
        }
      } catch (error) {
        if (error?.name === "AbortError") return;
        console.error(error);
        if (mounted) {
          const raw = String(error?.message || "Filtering failed.");
          setFilterError(raw.slice(0, 220));
        }
      }
    };

    const timer = window.setTimeout(() => {
      void loadFilteredBuildings();
    }, 250);

    return () => {
      mounted = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [activeDatasetKey, filters, isFilterActive]);

  useEffect(() => {
    const handleFullscreenChange = () => {
      const fullscreenElement = document.fullscreenElement;
      const nowFullscreen = fullscreenElement === fullscreenRef.current;
      setIsFullscreen(nowFullscreen);

      // Let Google Maps recalculate its viewport after fullscreen transitions.
      window.setTimeout(() => {
        window.dispatchEvent(new Event("resize"));
      }, 150);
    };

    document.addEventListener("fullscreenchange", handleFullscreenChange);
    return () => {
      document.removeEventListener("fullscreenchange", handleFullscreenChange);
    };
  }, []);

  const refreshDatasetCatalog = useCallback(async () => {
    setHistoryLoading(true);
    setHistoryError("");
    try {
      const resp = await fetch("/api/datasets?limit=200");
      if (!resp.ok) {
        throw new Error(`Failed to fetch datasets: ${resp.status}`);
      }
      const payload = await resp.json();
      setDatasetCatalog(Array.isArray(payload.datasets) ? payload.datasets : []);
    } catch (error) {
      console.error(error);
      setHistoryError("Unable to refresh dataset history.");
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshDatasetCatalog();
  }, [refreshDatasetCatalog]);

  const historyBaseItems = useMemo(() => {
    const items = [];
    (datasetCatalog || []).forEach((row) => {
      const datasetKey = row?.dataset_key || row?.datasetKey;
      if (!datasetKey) return;

      items.push({
        datasetKey,
        buildingCount: null,
        updatedAt: row?.updated_at || row?.created_at || null,
        sourceFilename: row?.state_values?.shapefile_name || row?.filename || "Unknown file",
        source: "backend",
      });
    });

    return items.sort((a, b) => {
      const tA = a.updatedAt ? Date.parse(a.updatedAt) : 0;
      const tB = b.updatedAt ? Date.parse(b.updatedAt) : 0;
      return tB - tA;
    });
  }, [datasetCatalog]);

  useEffect(() => {
    setDatasetLabels((prev) => {
      const next = { ...prev };
      let changed = false;
      const validKeys = new Set(historyBaseItems.map((item) => item.datasetKey));

      Object.keys(next).forEach((key) => {
        if (!validKeys.has(key)) {
          delete next[key];
          changed = true;
        }
      });

      let maxIndex = 0;
      Object.values(next).forEach((label) => {
        const match = /^Dataset (\d+)$/i.exec(String(label || "").trim());
        if (match) {
          const n = Number(match[1]);
          if (Number.isFinite(n)) maxIndex = Math.max(maxIndex, n);
        }
      });

      historyBaseItems.forEach((item) => {
        if (!next[item.datasetKey]) {
          maxIndex += 1;
          next[item.datasetKey] = `Dataset ${maxIndex}`;
          changed = true;
        }
      });

      return changed ? next : prev;
    });
  }, [historyBaseItems]);

  const historyItems = useMemo(() => {
    return historyBaseItems.map((item, idx) => ({
      ...item,
      displayName: datasetLabels[item.datasetKey] || `Dataset ${idx + 1}`,
    }));
  }, [historyBaseItems, datasetLabels]);

  const handleSearch = () => {
    if (mapRef.current && searchQuery.trim()) {
      mapRef.current.runSearch(searchQuery);
    }
  };

  const handleCheckboxChange = (e) => {
    const { name, checked } = e.target;

    const updatedFilters = {
      ...filters,
      [name]: checked,
    };

    setFilters(updatedFilters);
  };

  const handleSliderChange = (e) => {
    const { name, value } = e.target;

    const updatedFilters = {
      ...filters,
      [name]: Number(value),
    };

    setFilters(updatedFilters);
  };

  const handleRoofColorToggle = (color) => {
    const alreadySelected = filters.roofColors.includes(color);

    const updatedFilters = {
      ...filters,
      roofColors: alreadySelected
        ? filters.roofColors.filter((c) => c !== color)
        : [...filters.roofColors, color],
    };

    setFilters(updatedFilters);
  };

  const handleClearHistory = () => {
    setDatasetLabels({});
    localStorage.removeItem("datasetLabels");
    setEditingDatasetKey(null);
    setEditingLabelDraft("");
    if (historyClickTimerRef.current) {
      window.clearTimeout(historyClickTimerRef.current);
      historyClickTimerRef.current = null;
    }
    setActiveShapefileName("");
    setActiveDatasetKey(null);
    setSegmentGeoJson(null);
    setHighlightedBuildings([]);
    setUploadedBuildingsGeoJson(null);
    setMapCenter(null);
    setFilterError("");
    setFilters({
      nearWater: false,
      nearGreens: false,
      minAreaSqm: 0,
      maxDistanceToRoad: DEFAULT_MAX_DISTANCE_TO_ROAD_M,
      roofColors: [],
    });
  };

  const handleHistoryFileClick = async (historyItem) => {
    if (!historyItem?.datasetKey) return;
    setActiveShapefileName(historyItem.displayName);
    setActiveDatasetKey(historyItem.datasetKey);
    await fileUploadRef.current?.handleHistoryClick({
      datasetKey: historyItem.datasetKey,
      filename: historyItem.displayName,
    });
  };

  const beginInlineRename = (historyItem) => {
    if (!historyItem?.datasetKey) return;
    if (historyClickTimerRef.current) {
      window.clearTimeout(historyClickTimerRef.current);
      historyClickTimerRef.current = null;
    }
    setEditingDatasetKey(historyItem.datasetKey);
    setEditingLabelDraft(historyItem.displayName || datasetLabels[historyItem.datasetKey] || "");
  };

  const commitInlineRename = (datasetKey) => {
    if (!datasetKey) return;
    const trimmed = editingLabelDraft.trim();
    if (trimmed) {
      setDatasetLabels((prev) => ({
        ...prev,
        [datasetKey]: trimmed,
      }));

      if (activeDatasetKey === datasetKey) {
        setActiveShapefileName(trimmed);
      }
    }

    setEditingDatasetKey(null);
    setEditingLabelDraft("");
  };

  const cancelInlineRename = () => {
    setEditingDatasetKey(null);
    setEditingLabelDraft("");
  };

  const handleHistoryCardClick = (historyItem) => {
    if (!historyItem?.datasetKey) return;
    if (editingDatasetKey === historyItem.datasetKey) return;

    if (historyClickTimerRef.current) {
      window.clearTimeout(historyClickTimerRef.current);
    }
    historyClickTimerRef.current = window.setTimeout(() => {
      void handleHistoryFileClick(historyItem);
      historyClickTimerRef.current = null;
    }, 220);
  };

  const handleHistoryCardDoubleClick = (historyItem) => {
    beginInlineRename(historyItem);
  };

  const handleDeleteHistoryItem = async (historyItem) => {
    if (!historyItem?.datasetKey) return;

    const confirmed = window.confirm(`Delete dataset "${historyItem.displayName}" from history?`);
    if (!confirmed) return;

    const datasetKey = historyItem.datasetKey;
    setDeletingDatasetKeys((prev) => {
      const next = new Set(prev);
      next.add(datasetKey);
      return next;
    });

    try {
      const resp = await fetch(`/api/datasets/${encodeURIComponent(datasetKey)}`, {
        method: "DELETE",
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`Delete failed: ${resp.status} ${errText}`);
      }

      setDatasetLabels((prev) => {
        if (!prev[datasetKey]) return prev;
        const next = { ...prev };
        delete next[datasetKey];
        return next;
      });

      if (activeDatasetKey === datasetKey) {
        setActiveDatasetKey(null);
        setActiveShapefileName("");
        setSegmentGeoJson(null);
        setHighlightedBuildings([]);
        setUploadedBuildingsGeoJson(null);
      }
      if (editingDatasetKey === datasetKey) {
        setEditingDatasetKey(null);
        setEditingLabelDraft("");
      }

      await refreshDatasetCatalog();
    } catch (error) {
      console.error(error);
      window.alert("Failed to delete history item.");
    } finally {
      setDeletingDatasetKeys((prev) => {
        const next = new Set(prev);
        next.delete(datasetKey);
        return next;
      });
    }
  };

  const handleGenerateReport = async () => {
    if (!activeDatasetKey) return;
    const datasetKey = activeDatasetKey;
    if (!datasetKey) {
      window.alert("No dataset key found for selected history item.");
      return;
    }

    try {
      const resp = await fetch("/api/report/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_key: datasetKey,
          use_cached_pdf: true,
        }),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`Report generation failed: ${resp.status} ${errText}`);
      }

      const contentDisposition = resp.headers.get("Content-Disposition") || "";
      const headerFilename = resp.headers.get("X-Report-Filename") || "";
      const match = contentDisposition.match(/filename="?([^"]+)"?/i);
      const resolvedFilename = (headerFilename || (match?.[1] ?? "")).trim()
        || `Report_${datasetKey}.pdf`;

      const blob = await resp.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = resolvedFilename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (error) {
      console.error(error);
      window.alert("Failed to generate report.");
    }
  };

  const toggleFullscreen = async () => {
    const container = fullscreenRef.current;
    if (!container) return;

    try {
      if (document.fullscreenElement === container) {
        await document.exitFullscreen();
      } else {
        await container.requestFullscreen();
      }
    } catch (error) {
      console.error("Fullscreen toggle failed:", error);
    }
  };

  return (
    <div className="page" style={{ position: "relative", height: "100vh" }}>
      <main
        ref={fullscreenRef}
        className={`mapFull ${isFullscreen ? "is-fullscreen" : ""}`}
        style={{ position: "relative" }}
      >
        <MapView
          ref={mapRef}
          segmentGeoJson={segmentGeoJson}
          setSegmentGeoJson={setSegmentGeoJson}
          highlightedBuildings={highlightedBuildings}
          batchPolygonView={batchPolygonView}
          activeDatasetKey={activeDatasetKey}
          mapCenter={mapCenter}
          uploadedBuildingsGeoJson={uploadedBuildingsGeoJson}
          onToggleFullscreen={toggleFullscreen}
          isFullscreen={isFullscreen}
        />

        <div className={`side-panel ${isSidePanelOpen ? "expanded" : "collapsed"}`}>
          <div className="side-panel-header">

            <button
              className="side-panel-toggle"
              onClick={() => setIsSidePanelOpen((prev) => !prev)}
              title={isSidePanelOpen ? "Collapse panel" : "Expand panel"}
            >
              {isSidePanelOpen ? "−" : "☰"}
            </button>
          </div>

          {isSidePanelOpen && (
            <>
              <div className="side-panel-section">
                <h2>Filters</h2>

                <FilterPanel
                  isOpen={true}
                  filters={filters}
                  onCheckboxChange={handleCheckboxChange}
                  onSliderChange={handleSliderChange}
                  onRoofColorToggle={handleRoofColorToggle}
                  embedded
                />
                {filterError && (
                  <div style={{ fontSize: "12px", color: "#b91c1c", marginTop: "8px" }}>
                    {filterError}
                  </div>
                )}
              </div>

              <div className="side-panel-section">
                <h2>Overlay View</h2>
                <div className="view-toggle-row">
                  <button
                    type="button"
                    className={`view-toggle-btn ${batchPolygonView === "segmentation" ? "active" : ""}`}
                    onClick={() => setBatchPolygonView("segmentation")}
                  >
                    Segmentation
                  </button>
                  <button
                    type="button"
                    className={`view-toggle-btn ${batchPolygonView === "shapefile" ? "active" : ""}`}
                    onClick={() => setBatchPolygonView("shapefile")}
                  >
                    Shapefile
                  </button>
                </div>
              </div>

              <div className="side-panel-section">
                <h2>History</h2>
                <ul className="history-list">
                  {historyItems.map((item) => (
                    <li key={item.datasetKey} className="history-item">
                      <div className={`history-entry ${item.datasetKey === activeDatasetKey ? "active" : ""}`}>
                        <div
                          role="button"
                          tabIndex={0}
                          className="history-entry-main"
                          onClick={() => handleHistoryCardClick(item)}
                          onDoubleClick={() => handleHistoryCardDoubleClick(item)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              handleHistoryCardClick(item);
                            }
                          }}
                        >
                          {editingDatasetKey === item.datasetKey ? (
                            <input
                              type="text"
                              className="history-rename-input"
                              value={editingLabelDraft}
                              autoFocus
                              onChange={(e) => setEditingLabelDraft(e.target.value)}
                              onBlur={() => commitInlineRename(item.datasetKey)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  e.preventDefault();
                                  commitInlineRename(item.datasetKey);
                                } else if (e.key === "Escape") {
                                  e.preventDefault();
                                  cancelInlineRename();
                                }
                              }}
                              onClick={(e) => e.stopPropagation()}
                              onDoubleClick={(e) => e.stopPropagation()}
                            />
                          ) : (
                            <div className="history-file-name" title="Double-click to rename">
                              {item.displayName}
                            </div>
                          )}
                          <div className="history-source-name" title={item.sourceFilename || "Unknown file"}>
                            {item.sourceFilename || "Unknown file"}
                          </div>
                          <div className="history-meta">
                            {item.updatedAt && <span>Processed {new Date(item.updatedAt).toLocaleString()}</span>}
                          </div>
                        </div>
                        <button
                          type="button"
                          className="history-delete-btn"
                          title="Delete this dataset"
                          onClick={() => void handleDeleteHistoryItem(item)}
                          disabled={deletingDatasetKeys.has(item.datasetKey)}
                        >
                          {deletingDatasetKeys.has(item.datasetKey) ? "..." : "×"}
                        </button>
                      </div>
                    </li>
                  ))}
                </ul>

                {historyLoading && <div style={{ fontSize: "12px", color: "#666" }}>Refreshing datasets...</div>}
                {historyError && <div style={{ fontSize: "12px", color: "#b91c1c" }}>{historyError}</div>}

                {historyItems.length > 0 && (
                  <div className="history-actions">
                    <button
                      className="history-report-button"
                      type="button"
                      onClick={handleGenerateReport}
                      disabled={!activeDatasetKey}
                    >
                      Generate Report
                    </button>
                    <button type="button" onClick={handleClearHistory}>Reset view</button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>

        <div className="file-upload-container" id="shapefileInput">
          <div className="upload-filter-row">
            <FileUpload
              ref={fileUploadRef}
              setSegmentGeoJson={setSegmentGeoJson}
              setMapCenter={setMapCenter}
              setUploadedBuildingsGeoJson={setUploadedBuildingsGeoJson}
              setHighlightedBuildings={setHighlightedBuildings}
              onShapefileSelected={setActiveShapefileName}
              onDatasetKeySelected={setActiveDatasetKey}
              onUploadCompleted={() => void refreshDatasetCatalog()}
            />

            <input
              type="text"
              placeholder="Search location..."
              className="search-bar"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleSearch()}
            />

            <button className="upload-button-styled" onClick={handleSearch}>
              Search
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}
