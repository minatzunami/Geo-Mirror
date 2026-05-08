"""
Geo-Mirror  -  Building Change Detection Report
================================================
Academic-style A4 portrait PDF.

  Page 1  -- Cover and metadata
  Page 2  -- Results (summary table + detailed table)
  Page 3  -- Spatial overview map
  Appendix -- Per-building panels (optional)

Public entry point:
    generate_report_pdf(gdf, results, shapefile_name, generated_at, metadata) -> bytes
"""
import io
import logging
from datetime import datetime
from typing import Any

import geopandas as gpd
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------
_R = "Helvetica"
_B = "Helvetica-Bold"
_I = "Helvetica-Oblique"
_U = "Helvetica"


def _reg() -> None:
    global _R, _B, _I, _U
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    S = "/System/Library/Fonts/Supplemental"
    try:
        pdfmetrics.registerFont(TTFont("Ar",  f"{S}/Arial.ttf"))
        pdfmetrics.registerFont(TTFont("ArB", f"{S}/Arial Bold.ttf"))
        pdfmetrics.registerFont(TTFont("ArI", f"{S}/Arial Italic.ttf"))
        _R, _B, _I = "Ar", "ArB", "ArI"
    except Exception:
        pass
    try:
        pdfmetrics.registerFont(TTFont("ArU", "/Library/Fonts/Arial Unicode.ttf"))
        _U = "ArU"
    except Exception:
        pass


_reg()

# ---------------------------------------------------------------------------
# Colour palette  (muted, academic)
# ---------------------------------------------------------------------------
_INK  = (0.10, 0.10, 0.10)   # near-black body text
_HEAD = (0.15, 0.15, 0.15)   # section headings -- slightly lighter than ink
_GREY = (0.45, 0.47, 0.50)   # captions, footnotes, secondary text
_RULE = (0.80, 0.82, 0.84)   # horizontal rules and table borders
_ALT  = (0.95, 0.95, 0.96)   # alternate table row
_THBG = (0.88, 0.89, 0.90)   # table header background
_WHITE = (1.0, 1.0, 1.0)

# Status colours: kept muted so they read well on white
_ST = {
    "unchanged": (0.10, 0.42, 0.22),
    "modified":  (0.60, 0.38, 0.04),
    "removed":   (0.52, 0.10, 0.10),
    "added":     (0.12, 0.30, 0.55),
    None:        (0.60, 0.62, 0.64),
}
_ST_LBL = {
    "unchanged": "Unchanged",
    "modified":  "Modified",
    "removed":   "Removed",
    "added":     "Added",
    None:        "Not analysed",
}

# Default metadata (overridden by caller)
_META_DEFAULTS: dict[str, Any] = {
    "report_id":    "GEO-UNKNOWN",
    "organisation": "",
    "project":      "",
    "area":         "",
    "event":        "",
    "baseline":     "",
    "satellite":    "Google Maps Static API, Zoom 19, approx. 0.12 m/px",
    "model":        "SAM ViT-L (Meta AI Research, 2023)",
    "thresholds":   "Unchanged >= 0.85 IoU; Modified 0.10-0.85; Removed < 0.10",
    "crs":          "WGS-84 EPSG:4326",
}

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _h(rgb: tuple) -> str:
    """RGB tuple (0-1 floats) to hex colour string."""
    return "#{:02X}{:02X}{:02X}".format(*(int(c * 255) for c in rgb))


def _c(rgb: tuple):
    from reportlab.lib import colors
    return colors.Color(*rgb)


def _p(text: str, style):
    from reportlab.platypus import Paragraph
    return Paragraph(text, style)


def _safe(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _counts(results: list[dict]) -> dict[str, int]:
    c = {"unchanged": 0, "modified": 0, "removed": 0, "added": 0}
    for x in results:
        s = x.get("status")
        if s in c:
            c[s] += 1
    return c


def _fit(png: bytes, max_w_cm: float, max_h_cm: float):
    """Fit a PNG into max dimensions (cm), preserving aspect ratio."""
    from reportlab.platypus import Image as RLI
    from reportlab.lib.units import cm
    pil = Image.open(io.BytesIO(png))
    pw, ph = pil.size
    s = min((max_w_cm * cm) / pw, (max_h_cm * cm) / ph, 1.0)
    return RLI(io.BytesIO(png), width=pw * s, height=ph * s)


def _hr(story: list, thick: float = 0.3) -> None:
    from reportlab.platypus import HRFlowable
    story.append(HRFlowable(
        width="100%", thickness=thick,
        color=_c(_RULE), spaceAfter=4, spaceBefore=0,
    ))


# ---------------------------------------------------------------------------
# Paragraph styles
# ---------------------------------------------------------------------------

def _styles() -> dict:
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

    ink = _h(_INK)
    hd  = _h(_HEAD)
    gr  = _h(_GREY)
    wh  = _h(_WHITE)
    th  = _h(_THBG)

    def s(name, **kw):
        return ParagraphStyle(name, **kw)

    return {
        # Cover page
        "title":  s("title",  fontName=_B, fontSize=13,  textColor=hd,  leading=18, spaceAfter=4),
        "sub":    s("sub",    fontName=_I, fontSize=9,   textColor=gr,  leading=13),
        "kw":     s("kw",     fontName=_R, fontSize=7.5, textColor=gr,  leading=11),
        # Metadata table
        "ml":     s("ml",     fontName=_B, fontSize=8,   textColor=ink, leading=11),
        "mv":     s("mv",     fontName=_U, fontSize=8,   textColor=ink, leading=11),
        # Body
        "abs":    s("abs",    fontName=_R, fontSize=8.5, textColor=ink, leading=13, alignment=TA_JUSTIFY),
        "h1":     s("h1",     fontName=_B, fontSize=9.5, textColor=hd,  leading=13, spaceBefore=4, spaceAfter=2),
        "body":   s("body",   fontName=_R, fontSize=8.5, textColor=ink, leading=13, alignment=TA_JUSTIFY),
        "cap":    s("cap",    fontName=_I, fontSize=7,   textColor=gr,  leading=10, alignment=TA_CENTER, spaceBefore=2),
        "fn":     s("fn",     fontName=_R, fontSize=6.5, textColor=gr,  leading=9,  alignment=TA_JUSTIFY),
        # Tables
        "th":     s("th",     fontName=_B, fontSize=7.5, textColor=ink, leading=10, alignment=TA_CENTER),
        "thl":    s("thl",    fontName=_B, fontSize=7.5, textColor=ink, leading=10),
        "td":     s("td",     fontName=_R, fontSize=7.5, textColor=ink, leading=10, alignment=TA_CENTER),
        "tdl":    s("tdl",    fontName=_R, fontSize=7.5, textColor=ink, leading=10),
        "tdr":    s("tdr",    fontName=_R, fontSize=7.5, textColor=ink, leading=10, alignment=TA_LEFT),
    }


# ---------------------------------------------------------------------------
# Header / footer
# ---------------------------------------------------------------------------

def _hf(shapefile: str, generated_at: datetime, report_id: str):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm

    W, H = A4
    mx = 2.0 * cm

    def draw(canvas, doc):
        canvas.saveState()
        if doc.page > 1:
            canvas.setStrokeColorRGB(*_RULE)
            canvas.setLineWidth(0.3)
            canvas.line(mx, H - 1.45 * cm, W - mx, H - 1.45 * cm)
            canvas.setFont(_R, 6.5)
            canvas.setFillColorRGB(*_GREY)
            canvas.drawString(mx, H - 1.25 * cm, "Geo-Mirror  Building Change Detection Report")
            canvas.drawRightString(W - mx, H - 1.25 * cm, _safe(shapefile))
        canvas.setStrokeColorRGB(*_RULE)
        canvas.setLineWidth(0.3)
        canvas.line(mx, 1.5 * cm, W - mx, 1.5 * cm)
        canvas.setFont(_R, 6.5)
        canvas.setFillColorRGB(*_GREY)
        canvas.drawString(mx, 1.2 * cm, f"{report_id}  -  {generated_at.strftime('%d %B %Y')}")
        canvas.drawRightString(W - mx, 1.2 * cm, str(doc.page))
        canvas.restoreState()

    def draw_first(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColorRGB(*_RULE)
        canvas.setLineWidth(0.3)
        canvas.line(2 * cm, 1.5 * cm, W - 2 * cm, 1.5 * cm)
        canvas.setFont(_R, 6.5)
        canvas.setFillColorRGB(*_GREY)
        canvas.drawString(2 * cm, 1.2 * cm, f"{report_id}  -  {generated_at.strftime('%d %B %Y')}")
        canvas.drawRightString(W - 2 * cm, 1.2 * cm, "1")
        canvas.restoreState()

    return draw_first, draw


# ---------------------------------------------------------------------------
# Figure 1: distribution bar chart (academic style)
# ---------------------------------------------------------------------------

def _make_chart(counts: dict, n: int) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order  = ["unchanged", "modified", "removed", "added"]
    labels = [_ST_LBL[k] for k in order]
    vals   = [counts.get(k, 0) for k in order]
    colours = [_h(_ST[k]) for k in order]

    fig, ax = plt.subplots(figsize=(6.5, 2.2), facecolor="white")
    bars = ax.bar(labels, vals, color=colours, width=0.5, zorder=2, linewidth=0)

    # Value labels above bars
    for bar, v in zip(bars, vals):
        if v > 0:
            pct = v / n * 100 if n else 0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                f"{v} ({pct:.0f}%)",
                ha="center", va="bottom",
                fontsize=7.5, color="#333333",
                fontfamily="DejaVu Sans",
            )

    ax.set_ylabel("Number of buildings", fontsize=8, color="#444444")
    ax.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 1)
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(_h(_RULE))
    ax.spines["bottom"].set_color(_h(_RULE))
    ax.tick_params(axis="both", colors="#555555", labelsize=8)
    ax.yaxis.set_tick_params(length=2)
    ax.xaxis.set_tick_params(length=0)

    plt.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Figure 2: spatial overview map
# ---------------------------------------------------------------------------

def _make_map(gdf: gpd.GeoDataFrame, result_map: dict) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(8.5, 7.0), facecolor="white")
    gdf_wm = gdf.to_crs(epsg=3857)

    # Unanalysed buildings (light grey, faint)
    for idx, row in gdf_wm.iterrows():
        if int(idx) in result_map:
            continue
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        for p in (list(geom.geoms) if hasattr(geom, "geoms") else [geom]):
            if p.geom_type == "Polygon":
                xs, ys = p.exterior.xy
                ax.fill(xs, ys, alpha=0.12, fc=_h(_ST[None]), ec="#CCCCCC", lw=0.2, zorder=2)

    # Analysed buildings coloured by status
    for idx, r in result_map.items():
        if idx < 0:
            continue
        try:
            geom = gdf_wm.loc[idx, "geometry"]
        except KeyError:
            continue
        if geom is None or geom.is_empty:
            continue
        st = r["status"]
        fc = _h(_ST[st])
        ec = _h(tuple(max(0.0, c - 0.10) for c in _ST[st]))
        for p in (list(geom.geoms) if hasattr(geom, "geoms") else [geom]):
            if p.geom_type == "Polygon":
                xs, ys = p.exterior.xy
                ax.fill(xs, ys, alpha=0.78, fc=fc, ec=ec, lw=0.5, zorder=4)

    # Basemap
    try:
        import contextily as cx
        cx.add_basemap(
            ax, crs=gdf_wm.crs.to_string(),
            source=cx.providers.CartoDB.Positron,
            zoom="auto", zorder=1, alpha=1.0,
        )
    except Exception as e:
        log.warning("Basemap unavailable: %s", e)
        ax.set_facecolor("#F5F5F5")

    # Legend
    patches = [
        mpatches.Patch(
            fc=_h(_ST[s]),
            alpha=0.78 if s else 0.15,
            ec=_h(_ST[s]),
            lw=0.5,
            label=_ST_LBL[s],
        )
        for s in ("unchanged", "modified", "removed", "added", None)
    ]
    leg = ax.legend(
        handles=patches, loc="lower right", fontsize=8.5,
        framealpha=0.96, edgecolor="#CCCCCC", fancybox=False,
        borderpad=0.7, labelspacing=0.45,
        title="Change classification", title_fontsize=8.5,
    )
    leg.get_title().set_fontweight("bold")

    ax.set_axis_off()
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=200, bbox_inches="tight",
                facecolor="white", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Page 1 -- Cover and metadata
# ---------------------------------------------------------------------------

def _page1(story, st, meta, shapefile, total, n_anal, results, bounds, dt):
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.units import cm
    from reportlab.lib.pagesizes import A4

    W, _ = A4
    uw = W - 4 * cm
    west, south, east, north = bounds
    counts = _counts(results)
    n = len(results)
    ious = [r["iou"] for r in results if r.get("status") != "added" and r.get("iou") is not None]
    mean_iou = float(np.mean(ious)) if ious else 0.0

    # Title block
    story.append(_p("Building Change Detection Report", st["title"]))
    if meta.get("project"):
        story.append(_p(_safe(meta["project"]), st["sub"]))
    story.append(Spacer(1, 0.15 * cm))
    story.append(_p(
        f"Report ID: {_safe(meta['report_id'])}  -  "
        f"Generated {dt.strftime('%d %B %Y')}  -  {_safe(meta['model'])}",
        st["kw"],
    ))
    story.append(Spacer(1, 0.4 * cm))
    _hr(story, 0.6)
    story.append(Spacer(1, 0.15 * cm))

    # Abstract
    changed = counts.get("modified", 0) + counts.get("removed", 0) + counts.get("added", 0)
    pct_unch = counts.get("unchanged", 0) / n * 100 if n else 0
    story.append(_p(
        f"This report presents an automated structural change assessment for "
        f"<b>{n_anal} building footprints</b>"
        + (f" in {_safe(meta['area'])}" if meta.get("area") else "")
        + (f" following the {_safe(meta['event'])}" if meta.get("event") else "")
        + f". Reference polygons"
        + (f" from {_safe(meta['baseline'])}" if meta.get("baseline") else "")
        + f" were compared against current satellite imagery using {_safe(meta['model'])}. "
        f"Of the {n_anal} assessed structures, "
        f"<b>{counts.get('unchanged', 0)} ({pct_unch:.0f}%) "
        f"show no detectable change</b>, "
        f"{counts.get('modified', 0)} exhibit partial modification, "
        f"{counts.get('removed', 0)} appear to have been removed, and "
        f"{counts.get('added', 0)} new structures were detected. "
        f"Mean Intersection-over-Union (IoU) across assessed buildings: <b>{mean_iou:.3f}</b>.",
        st["abs"],
    ))
    story.append(Spacer(1, 0.4 * cm))
    _hr(story)
    story.append(Spacer(1, 0.15 * cm))

    # Metadata table
    rows = []
    if meta.get("area"):
        rows.append(("Study area", _safe(meta["area"])))
    if meta.get("event"):
        rows.append(("Event", _safe(meta["event"])))
    if meta.get("baseline"):
        rows.append(("Baseline", _safe(meta["baseline"])))
    rows += [
        ("Satellite imagery", _safe(meta["satellite"])),
        ("Segmentation model", _safe(meta["model"])),
        ("Classification thresholds", _safe(meta["thresholds"])),
        ("Coordinate reference system", _safe(meta["crs"])),
        ("Geographic extent",
         f"{west:.5f} to {east:.5f} deg E;  {south:.5f} to {north:.5f} deg N"),
        ("Shapefile", _safe(shapefile)),
        ("Total buildings in shapefile", str(total)),
        ("Buildings analysed", str(n_anal)),
    ]

    lw = 4.5 * cm
    data = [[_p(k, st["ml"]), _p(v, st["mv"])] for k, v in rows]
    tbl = Table(data, colWidths=[lw, uw - lw])
    tbl.setStyle(TableStyle([
        ("TOPPADDING",     (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING",    (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",   (0, 0), (-1, -1), 4),
        ("LINEBELOW",      (0, 0), (-1, -2), 0.25, _c(_RULE)),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [_c(_WHITE), _c(_ALT)]),
        ("VALIGN",         (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.5 * cm))
    _hr(story)
    story.append(Spacer(1, 0.1 * cm))
    story.append(_p(
        "Note: This report is based on the current dataset and model outputs "
        "and should be reviewed before operational use. "
        "All area measurements are approximate.",
        st["fn"],
    ))
    story.append(PageBreak())


# ---------------------------------------------------------------------------
# Page 2 -- Results
# ---------------------------------------------------------------------------

def _page2(story, st, results, total):
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.units import cm
    from reportlab.lib.pagesizes import A4

    W, _ = A4
    uw = W - 4 * cm
    counts = _counts(results)
    n = len(results)
    ious = [r["iou"] for r in results if r.get("status") != "added" and r.get("iou") is not None]
    mean_iou   = float(np.mean(ious))   if ious else 0.0
    min_iou    = float(np.min(ious))    if ious else 0.0
    max_iou    = float(np.max(ious))    if ious else 0.0
    median_iou = float(np.median(ious)) if ious else 0.0

    # Section heading
    story.append(_p("Results Summary", st["h1"]))
    _hr(story)
    story.append(Spacer(1, 0.15 * cm))

    # Summary statistics table (replaces flashy stat cards)
    sum_data = [
        [_p("Category", st["th"]), _p("Count", st["th"]), _p("Percentage", st["th"])],
        [_p("Unchanged",            st["td"]), _p(str(counts.get("unchanged", 0)), st["td"]), _p(f"{counts.get('unchanged', 0)/n*100:.1f}%" if n else "N/A", st["td"])],
        [_p("Modified",             st["td"]), _p(str(counts.get("modified",  0)), st["td"]), _p(f"{counts.get('modified',  0)/n*100:.1f}%" if n else "N/A", st["td"])],
        [_p("Removed",              st["td"]), _p(str(counts.get("removed",   0)), st["td"]), _p(f"{counts.get('removed',   0)/n*100:.1f}%" if n else "N/A", st["td"])],
        [_p("Added (new)",          st["td"]), _p(str(counts.get("added",     0)), st["td"]), _p(f"{counts.get('added',     0)/n*100:.1f}%" if n else "N/A", st["td"])],
        [_p("<b>Total analysed</b>", st["td"]), _p(f"<b>{n}</b>",                  st["td"]), _p("<b>100%</b>",                                               st["td"])],
    ]
    cw3 = [uw * 0.45, uw * 0.275, uw * 0.275]
    sum_tbl = Table(sum_data, colWidths=cw3)
    sum_ts = [
        ("BACKGROUND",    (0, 0), (-1,  0), _c(_THBG)),
        ("LINEBELOW",     (0, 0), (-1,  0), 0.5, _c(_RULE)),
        ("LINEABOVE",     (0, -1),(-1, -1), 0.5, _c(_RULE)),
        ("LINEBELOW",     (0, -1),(-1, -1), 0.5, _c(_RULE)),
        ("LINEBELOW",     (0, 1), (-1, -2), 0.2, _c(_RULE)),
        ("TOPPADDING",    (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]
    for i in range(1, len(sum_data) - 1):
        if i % 2 == 0:
            sum_ts.append(("BACKGROUND", (0, i), (-1, i), _c(_ALT)))
    sum_tbl.setStyle(TableStyle(sum_ts))
    story.append(sum_tbl)
    story.append(_p("Table 1. Change classification summary.", st["cap"]))
    story.append(Spacer(1, 0.4 * cm))

    # IoU statistics table
    story.append(_p("Segmentation Quality Metrics", st["h1"]))
    _hr(story)
    story.append(Spacer(1, 0.15 * cm))
    iou_data = [
        [_p("Metric", st["th"]), _p("Value", st["th"])],
        [_p("Mean IoU (non-added buildings)",   st["tdr"]), _p(f"{mean_iou:.4f}",   st["td"])],
        [_p("Median IoU",                        st["tdr"]), _p(f"{median_iou:.4f}", st["td"])],
        [_p("Minimum IoU",                       st["tdr"]), _p(f"{min_iou:.4f}",    st["td"])],
        [_p("Maximum IoU",                       st["tdr"]), _p(f"{max_iou:.4f}",    st["td"])],
        [_p("Buildings assessed (total)",        st["tdr"]), _p(str(n),              st["td"])],
        [_p("Buildings in shapefile (total)",    st["tdr"]), _p(str(total),          st["td"])],
    ]
    cw2 = [uw * 0.65, uw * 0.35]
    iou_tbl = Table(iou_data, colWidths=cw2)
    iou_ts = [
        ("BACKGROUND",    (0, 0), (-1,  0), _c(_THBG)),
        ("LINEBELOW",     (0, 0), (-1,  0), 0.5, _c(_RULE)),
        ("LINEBELOW",     (0, -1),(-1, -1), 0.5, _c(_RULE)),
        ("LINEBELOW",     (0, 1), (-1, -2), 0.2, _c(_RULE)),
        ("TOPPADDING",    (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]
    for i in range(1, len(iou_data)):
        if i % 2 == 0:
            iou_ts.append(("BACKGROUND", (0, i), (-1, i), _c(_ALT)))
    iou_tbl.setStyle(TableStyle(iou_ts))
    story.append(iou_tbl)
    story.append(_p("Table 2. Segmentation quality metrics. IoU = Intersection-over-Union.", st["cap"]))
    story.append(Spacer(1, 0.4 * cm))

    # Distribution chart
    story.append(_p("Change Status Distribution", st["h1"]))
    _hr(story)
    story.append(Spacer(1, 0.1 * cm))
    png = _make_chart(counts, n)
    story.append(_fit(png, (uw / 28.35) * 0.75, 3.5))
    story.append(_p(
        "Figure 1. Distribution of building change classifications across all assessed structures.",
        st["cap"],
    ))
    story.append(Spacer(1, 0.4 * cm))

    # Detailed results table
    story.append(_p("Per-Building Results", st["h1"]))
    _hr(story)
    story.append(Spacer(1, 0.1 * cm))

    col_w = [1.1*cm, 2.2*cm, 2.2*cm, 2.0*cm, 2.0*cm, 1.6*cm, 1.5*cm, 3.9*cm]
    hdr = [
        _p("ID",              st["th"]),
        _p("Lat. (deg N)",    st["th"]),
        _p("Lon. (deg E)",    st["th"]),
        _p("Ref. Area\n(m2)", st["th"]),
        _p("SAM Area\n(m2)",  st["th"]),
        _p("IoU",             st["th"]),
        _p("Conf.",           st["th"]),
        _p("Classification",  st["thl"]),
    ]
    rows_data = [hdr]
    for r in results:
        idx = r["building_idx"]
        s   = r.get("status", "unchanged")
        col = _h(_ST[s])
        rows_data.append([
            _p(str(idx) if idx >= 0 else "new",                            st["td"]),
            _p(f"{r['lat']:.5f}",                                          st["td"]),
            _p(f"{r['lon']:.5f}",                                          st["td"]),
            _p(f"{r.get('shp_area_m2', 0):,.0f}" if idx >= 0 else "n/a",  st["td"]),
            _p(f"{r.get('sam_area_m2', 0):,.0f}",                         st["td"]),
            _p(f"{r.get('iou', 0):.3f}" if idx >= 0 else "n/a",           st["td"]),
            _p(f"{r.get('score', 0):.3f}",                                 st["td"]),
            _p(f'<font color="{col}">*</font>  {_ST_LBL[s]}',             st["tdl"]),
        ])

    ts = [
        ("BACKGROUND",    (0, 0), (-1,  0), _c(_THBG)),
        ("LINEBELOW",     (0, 0), (-1,  0), 0.5, _c(_RULE)),
        ("LINEBELOW",     (0, -1),(-1, -1), 0.5, _c(_RULE)),
        ("LINEBELOW",     (0, 1), (-1, -2), 0.2, _c(_RULE)),
        ("TOPPADDING",    (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 4),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 4),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("ALIGN",         (7, 0), (7, -1),  "LEFT"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]
    for i in range(1, len(rows_data)):
        if i % 2 == 0:
            ts.append(("BACKGROUND", (0, i), (-1, i), _c(_ALT)))

    tbl = Table(rows_data, colWidths=col_w, repeatRows=1)
    tbl.setStyle(TableStyle(ts))
    story.append(tbl)
    story.append(_p(
        "Table 3. Per-building segmentation results. "
        "ID = shapefile index ('new' for structures not present in baseline). "
        "Ref. Area = reference footprint area; SAM Area = model-predicted footprint area; "
        "IoU = Intersection-over-Union; Conf. = model confidence score.",
        st["cap"],
    ))
    story.append(PageBreak())


# ---------------------------------------------------------------------------
# Page 3 -- Spatial overview map
# ---------------------------------------------------------------------------

def _page3(story, st, gdf, results):
    from reportlab.platypus import Spacer, Table, TableStyle
    from reportlab.lib.units import cm
    from reportlab.lib.pagesizes import A4

    W, H = A4
    uw_cm    = (W - 4 * cm) / 28.35
    map_h_cm = (H - 4 * cm) / 28.35 - 5.6

    story.append(_p("Spatial Overview", st["h1"]))
    _hr(story)
    story.append(_p(
        "Figure 2 shows all building footprints overlaid on a street basemap. "
        "Coloured footprints indicate buildings assessed in this analysis run; "
        "grey footprints were present in the shapefile but not assessed.",
        st["body"],
    ))
    story.append(Spacer(1, 0.25 * cm))

    result_map = {r["building_idx"]: r for r in results if r["building_idx"] >= 0}
    png = _make_map(gdf, result_map)
    img = _fit(png, uw_cm, map_h_cm)

    wrapper = Table([[img]], colWidths=[(W - 4 * cm)])
    wrapper.setStyle(TableStyle([
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING",    (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
        ("BOX",           (0, 0), (-1, -1), 0.3, _c(_RULE)),
    ]))
    story.append(wrapper)
    story.append(_p(
        "Figure 2. Spatial distribution of building change classifications. "
        "Green = unchanged; amber = modified; red = removed; blue = added (new detection); "
        "grey = not assessed in this run. "
        "Basemap: CartoDB Positron / OpenStreetMap contributors.",
        st["cap"],
    ))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_report_pdf(
    gdf: gpd.GeoDataFrame | None = None,
    results: list[dict] | None = None,
    shapefile_name: str = "unknown.shp",
    generated_at: datetime | None = None,
    metadata: dict | None = None,
) -> bytes:
    """
    Generate an academic-style A4 portrait PDF report.

    Parameters
    ----------
    gdf            : GeoDataFrame of all shapefile buildings (for map page).
    results        : List of per-building result dicts. Each dict must contain:
                     building_idx, lat, lon, shp_area_m2, sam_area_m2,
                     iou, score, status, and optionally panel_img (PIL.Image).
    shapefile_name : Original shapefile name shown in headers.
    generated_at   : Report generation timestamp (defaults to now).
    metadata       : Optional dict to override any fields in _META_DEFAULTS.

    Returns
    -------
    bytes  -- PDF file contents.
    """
    from reportlab.platypus import SimpleDocTemplate, PageBreak
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm

    if generated_at is None:
        generated_at = datetime.now()
    meta    = {**_META_DEFAULTS, **(metadata or {})}
    results = results or []
    total   = len(gdf) if gdf is not None else len(results)

    if gdf is not None and len(gdf) > 0:
        b      = gdf.total_bounds
        bounds = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    elif results:
        lons   = [r["lon"] for r in results]
        lats   = [r["lat"] for r in results]
        bounds = (min(lons), min(lats), max(lons), max(lats))
    else:
        bounds = (0.0, 0.0, 0.0, 0.0)

    st  = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=2 * cm,
        title=f"Building Change Detection Report - {shapefile_name}",
        author="Geo-Mirror",
    )

    first, later = _hf(shapefile_name, generated_at, meta["report_id"])
    story: list = []

    if results:
        _page1(story, st, meta, shapefile_name, total, len(results), results, bounds, generated_at)
        _page2(story, st, results, total)
        if gdf is not None and len(gdf) > 0:
            _page3(story, st, gdf, results)
    else:
        # No results: single-page notice
        from reportlab.platypus import Spacer
        story.append(_p("Building Change Detection Report", st["title"]))
        story.append(Spacer(1, 0.4 * cm))
        _hr(story)
        story.append(Spacer(1, 0.2 * cm))
        story.append(_p(
            "No analysed buildings were found for this report request. "
            "Please run segmentation before generating a report.",
            st["body"],
        ))

    # Appendix: per-building panel images
    for r in results:
        if r.get("panel_img") is None:
            continue
        story.append(PageBreak())
        idx = r["building_idx"]
        s   = r.get("status", "unknown")
        story.append(_p(
            f"Appendix - Building {'No. ' + str(idx) if idx >= 0 else '(new detection)'}  -  "
            f"{_ST_LBL.get(s, s)}  -  IoU {r.get('iou', 0):.3f}",
            st["h1"],
        ))
        _hr(story)
        b2 = io.BytesIO()
        r["panel_img"].save(b2, format="PNG")
        b2.seek(0)
        uw_cm = (A4[0] - 4 * cm) / 28.35
        story.append(_fit(b2.read(), uw_cm, 20.0))

    doc.build(story, onFirstPage=first, onLaterPages=later)
    return buf.getvalue()
