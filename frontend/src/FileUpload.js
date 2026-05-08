import React, { useState, forwardRef, useImperativeHandle, useRef } from "react";
import { createPortal } from "react-dom";

const FileUpload = forwardRef(({
  setSegmentGeoJson,
  setMapCenter,
  setUploadedBuildingsGeoJson,
  setHighlightedBuildings,
  onShapefileSelected,
  onDatasetKeySelected,
  onUploadCompleted,
}, ref) => {
  const [message, setMessage] = useState("");
  const [buildingCount, setBuildingCount] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState(null);

  // Create a ref to link the custom button to the hidden file input.
  const fileInputRef = useRef(null);

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const showNotice = (text, type = "error") => {
    setUploadNotice({ text, type });
    window.setTimeout(() => {
      setUploadNotice((prev) => (prev?.text === text ? null : prev));
    }, 3500);
  };
  const CHANGE_TYPE_COLORS = {
    unmodified: "#22c55e",
    modified: "#f59e0b",
    removed: "#ef4444",
  };

  const fetchBuildingsWhenReady = async (datasetKey, timeoutMs = 120000, pollMs = 1500) => {
    const start = Date.now();
    const url = datasetKey
      ? `/api/buildings?dataset_key=${encodeURIComponent(datasetKey)}`
      : "/api/buildings";

    while (Date.now() - start < timeoutMs) {
      const resp = await fetch(url);
      if (resp.ok) {
        return resp.json();
      }

      // Upload is async; backend may still be processing.
      if (resp.status === 404 || resp.status === 409) {
        await sleep(pollMs);
        continue;
      }

      const text = await resp.text();
      throw new Error(`Buildings fetch failed: ${resp.status} ${text}`);
    }

    throw new Error("Timed out waiting for dataset processing.");
  };
  
  const loadBuildingsToMap = (data, successMessage) => {
    if (data.buildings?.length > 0) {
      setBuildingCount(Number(data.total ?? data.buildings.length));

      if (data.lat && data.lng) {
        setMapCenter({ lat: data.lat, lng: data.lng });
      }

      if (data.buildingsGeoJson) {
        setUploadedBuildingsGeoJson(data.buildingsGeoJson);
      }

      setHighlightedBuildings?.([]);
      setSegmentGeoJson?.(null);
      setMessage(successMessage);
    } else {
      setMessage("No buildings returned.");
    }
  };

  const featureToCoords = (feature) => {
    const ring = feature?.geometry?.coordinates?.[0];
    if (!Array.isArray(ring)) return [];
    return ring.map((point) => ({
      lat: Number(point?.[1]),
      lng: Number(point?.[0]),
    })).filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lng));
  };

  const toBatchOverlay = (result) => {
    if (!result || !Array.isArray(result.features)) return null;
    const shapefileFeature = result.features.find((f) => f?.properties?.source === "shapefile");
    const satelliteFeature = result.features.find((f) => f?.properties?.source === "satellite_segmentation");
    const shapefileCoords = featureToCoords(shapefileFeature);
    const segmentationCoords = featureToCoords(satelliteFeature);
    const coords = segmentationCoords.length > 0 ? segmentationCoords : shapefileCoords;
    if (coords.length === 0) return null;

    const changeType = result?.metrics?.change_type || "modified";
    return {
      id: `batch_${result.building_idx}`,
      coords,
      shapefileCoords,
      segmentationCoords,
      roofColor: CHANGE_TYPE_COLORS[changeType] || CHANGE_TYPE_COLORS.modified,
      type: `batch_${changeType}`,
      buildingIdx: Number(result.building_idx),
      changeType,
    };
  };

  const runBatchSegmentation = async (datasetKey) => {
    if (!datasetKey) return;

    setHighlightedBuildings?.([]);
    setMessage("Running batch segmentation...");

    const resp = await fetch("/api/segment/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_key: datasetKey, hashKey: datasetKey }),
    });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(`Batch segmentation failed: ${resp.status} ${errText}`);
    }

    if (!resp.body) {
      throw new Error("Batch segmentation stream missing response body.");
    }

    const decoder = new TextDecoder();
    const reader = resp.body.getReader();
    let buffer = "";
    const overlays = [];
    const batchErrors = [];

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      let newlineIndex = buffer.indexOf("\n");

      while (newlineIndex !== -1) {
        const line = buffer.slice(0, newlineIndex).trim();
        buffer = buffer.slice(newlineIndex + 1);

        if (line) {
          try {
            const chunk = JSON.parse(line);
            const doneCount = Number(chunk?.done || 0);
            const totalCount = Number(chunk?.total || 0);
            if (totalCount > 0) {
              setMessage(`Running batch segmentation... ${doneCount}/${totalCount}`);
            }

            const errText = chunk?.result?.error;
            if (typeof errText === "string" && errText.trim()) {
              batchErrors.push(errText.trim());
            }

            const overlay = toBatchOverlay(chunk?.result);
            if (overlay) overlays.push(overlay);
          } catch (error) {
            console.error("Failed to parse NDJSON line:", error, line);
          }
        }

        newlineIndex = buffer.indexOf("\n");
      }
    }

    if (overlays.length === 0 && batchErrors.length > 0) {
      const preview = batchErrors[0];
      throw new Error(`Batch segmentation returned only errors. First error: ${preview}`);
    }

    setHighlightedBuildings?.(overlays);
    if (batchErrors.length > 0) {
      setMessage(
        `Batch segmentation complete: ${overlays.length} buildings shown, ${batchErrors.length} errors (see console).`,
      );
      console.error("Batch segmentation errors:", batchErrors);
      return;
    }

    setMessage(`Batch segmentation complete: ${overlays.length} buildings shown.`);
  };

  const handleFileChangeAndUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    setIsUploading(true);
    setMessage("Uploading...");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const uploadResp = await fetch("/api/upload-zip", {
        method: 'POST',
        body: formData,
      });
      if (!uploadResp.ok) {
        let detailMessage = `Upload failed: ${uploadResp.status}`;
        try {
          const errPayload = await uploadResp.json();
          const detail = errPayload?.detail;
          if (typeof detail === "string") {
            detailMessage = detail;
          } else if (detail?.message) {
            detailMessage = String(detail.message);
          }
        } catch {
          // Keep default fallback message.
        }
        throw new Error(detailMessage);
      }
      
      // Fetch building indices after zip file upload
      const uploadData = await uploadResp.json();
      if (uploadData?.duplicate || uploadData?.created_new === false) {
        const duplicateText = String(uploadData?.message || "Duplicate dataset already exists.");
        showNotice(duplicateText, "error");
        setMessage(duplicateText);
        return;
      }
      setUploadNotice(null);

      // Fetch building + metadata after zip upload using hashKey
      const datasetKey = uploadData.dataset_key || uploadData.hashKey;
      setMessage("Processing dataset...");
      const buildingsData = await fetchBuildingsWhenReady(datasetKey);

      onShapefileSelected?.(uploadData.filename || file.name);
      onDatasetKeySelected?.(datasetKey || null);
      onUploadCompleted?.();
      
      loadBuildingsToMap(buildingsData, "Shapefile uploaded and buildings loaded. Click on the map to segment nearest building.");
      await runBatchSegmentation(datasetKey);
    } catch (err) {
      console.error(err);
      const rawReason = err instanceof Error ? err.message : String(err ?? "Unknown error");
      const compactReason = rawReason.replace(/\s+/g, " ").trim();
      const failText = `Error uploading shapefile or loading segment data: ${compactReason}`.slice(0, 600);
      setMessage(failText);
      showNotice(failText, "error");
    } finally {
      setIsUploading(false);
      // Reset input to allow re-uploading same file
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const triggerFileInput = () => {
    if (fileInputRef.current) fileInputRef.current.click();
  };

  const handleHistoryClick = async (target) => {
    const isObjectTarget = target && typeof target === "object";
    const filename = isObjectTarget ? target.filename : target;
    const datasetKey = isObjectTarget ? (target.datasetKey || target.hashKey) : null;
    if (!datasetKey) return;

    try {
      setMessage(`Loading dataset: ${filename}...`);
      let data = null;
      for (let attempts = 0; attempts < 80; attempts += 1) {
        const resp = await fetch("/api/load-by-hash", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_key: datasetKey, hashKey: datasetKey }),
        });
        if (resp.ok) {
          data = await resp.json();
          break;
        }
        if (resp.status === 404 || resp.status === 409) {
          await sleep(1500);
          continue;
        }
        throw new Error(`History load failed: ${resp.status}`);
      }
      if (!data) {
        throw new Error("Timed out waiting for saved dataset.");
      }
      onDatasetKeySelected?.(datasetKey);
      onShapefileSelected?.(filename || `dataset_${datasetKey.slice(0, 8)}`);
      loadBuildingsToMap(data, `Loaded dataset: ${filename || datasetKey}`);
    } catch (err) {
      console.error(err);
      setMessage("Error loading saved dataset.");
    }
  };

  useImperativeHandle(ref, () => ({
    handleHistoryClick,
  }));

  return (
    <div style={{ display: "inline-block" }}>
      {uploadNotice && typeof document !== "undefined" && createPortal(
        <div
          style={{
            position: "fixed",
            top: "20px",
            left: "50%",
            transform: "translateX(-50%)",
            zIndex: 3000,
            background: uploadNotice.type === "error" ? "#b91c1c" : "#065f46",
            color: "#fff",
            borderRadius: "10px",
            boxShadow: "0 10px 24px rgba(0,0,0,0.25)",
            padding: "10px 14px",
            fontSize: "13px",
            fontWeight: 600,
            maxWidth: "min(86vw, 680px)",
            textAlign: "center",
          }}
        >
          {uploadNotice.text}
        </div>,
        document.body,
      )}

      {/* Hidden file input */}
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileChangeAndUpload}
        style={{ display: "none" }}
        accept=".zip" 
      />

      {/* The single visible button */}
      <button 
        className="upload-button-styled" 
        onClick={triggerFileInput}
        disabled={isUploading}
      >
        {isUploading ? "Uploading..." : "Upload SHP"}
      </button>

      {/* Status Messages */}
      {message && (
        <p style={{ fontSize: "12px", margin: "5px 0 0 0", color: "#666" }}>
          {message}
        </p>
      )}

      {buildingCount !== null && (
        <div style={{ marginTop: "10px", fontSize: "13px" }}>
          <p>Total Buildings: <strong>{buildingCount}</strong></p>
        </div>
      )}
    </div>
  );
});

export default FileUpload;
