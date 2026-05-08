import React from "react";

const roofColorOptions = [
  "red",
  "blue",
  "green",
  "yellow",
  "white",
  "black",
  "grey",
  "brown",
  "orange",
  "pink",
  "purple",
  "unknown",
];

export default function FilterPanel({
  isOpen,
  filters,
  onCheckboxChange,
  onSliderChange,
  onRoofColorToggle,
  embedded = false,
}) {
  if (!isOpen) return null;

  return (
    <div className={`filter-panel-base ${embedded ? "embedded" : "floating"}`}>

      <label style={{ display: "block", marginBottom: "10px" }}>
        <input
          type="checkbox"
          name="nearWater"
          checked={filters.nearWater}
          onChange={onCheckboxChange}
        />
        {" "}Buildings near water body
      </label>

      <label style={{ display: "block", marginBottom: "14px" }}>
        <input
          type="checkbox"
          name="nearGreens"
          checked={filters.nearGreens}
          onChange={onCheckboxChange}
        />
        {" "}Buildings near greens
      </label>

      <div style={{ marginBottom: "14px" }}>
        <div style={{ marginBottom: "6px" }}>
          Building footprint area larger than {filters.minAreaSqm} sqm
        </div>
        <input
          type="range"
          name="minAreaSqm"
          min="0"
          max="5000"
          step="100"
          value={filters.minAreaSqm}
          onChange={onSliderChange}
          style={{ width: "100%" }}
        />
      </div>

      <div style={{ marginBottom: "14px" }}>
        <div style={{ marginBottom: "6px" }}>
          Buildings {filters.maxDistanceToRoad} meters or less from the road
        </div>
        <input
          type="range"
          name="maxDistanceToRoad"
          min="0"
          max="500"
          step="10"
          value={filters.maxDistanceToRoad}
          onChange={onSliderChange}
          style={{ width: "100%" }}
        />
      </div>

      <div>
        <div style={{ marginBottom: "8px" }}>Roof colour</div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(6, 26px)",
            gridAutoRows: "26px",
            gap: "10px",
            alignItems: "center",
          }}
        >
          {roofColorOptions.map((color) => {
            const isSelected = filters.roofColors.includes(color);
            const isUnknown = color === "unknown";

            return (
              <button
                key={color}
                type="button"
                onClick={() => onRoofColorToggle(color)}
                title={color}
                style={{
                  width: "26px",
                  height: "26px",
                  borderRadius: "50%",
                  border: isSelected ? "3px solid #111" : "1px solid #ccc",
                  background: isUnknown ? "#cbd5e1" : color,
                  cursor: "pointer",
                  color: "#111",
                  fontSize: "12px",
                  fontWeight: 700,
                  lineHeight: "20px",
                  textAlign: "center",
                }}
              >
                {isUnknown ? "?" : ""}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
