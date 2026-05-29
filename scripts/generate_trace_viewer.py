import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET


NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
TRACES_PER_SECTION = 3


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Neuron Trace Viewer</title>
  <style>
    :root {
      --bg: #f6f3ee;
      --ink: #1f2937;
      --muted: #6b7280;
      --card: rgba(255, 255, 255, 0.80);
      --grid: rgba(31, 41, 55, 0.10);
      --axis: rgba(31, 41, 55, 0.62);
      --dash: rgba(31, 41, 55, 0.50);
      --shadow: 0 18px 45px rgba(15, 23, 42, 0.12);
      --trace-1: #0f766e;
      --trace-2: #2563eb;
      --trace-3: #dc2626;
      --section-line: rgba(15, 23, 42, 0.07);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(37, 99, 235, 0.10), transparent 28%),
        radial-gradient(circle at top right, rgba(220, 38, 38, 0.10), transparent 30%),
        linear-gradient(180deg, #fbfaf7 0%, var(--bg) 100%);
      font-family: "Segoe UI Variable", "Helvetica Neue", Arial, sans-serif;
    }

    .page {
      width: min(1180px, calc(100vw - 32px));
      margin: 24px auto 40px;
    }

    .hero {
      display: flex;
      justify-content: space-between;
      align-items: end;
      gap: 16px;
      margin-bottom: 18px;
    }

    .title-block h1 {
      margin: 0 0 6px;
      font-size: clamp(28px, 4vw, 42px);
      letter-spacing: -0.03em;
      line-height: 1;
    }

    .title-block p {
      margin: 0;
      color: var(--muted);
      font-size: 15px;
    }

    .frame-chip {
      flex: 0 0 auto;
      min-width: 162px;
      padding: 12px 16px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.84);
      box-shadow: var(--shadow);
      color: var(--ink);
      text-align: right;
    }

    .frame-chip .label {
      display: block;
      color: var(--muted);
      font-size: 11px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      margin-bottom: 4px;
    }

    .frame-chip .value {
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
      font-size: 24px;
      font-weight: 700;
    }

    .viewer {
      position: relative;
      padding: 18px;
      border: 1px solid rgba(255, 255, 255, 0.7);
      border-radius: 28px;
      background: var(--card);
      backdrop-filter: blur(14px);
      box-shadow: var(--shadow);
      overflow: hidden;
    }

    .viewer::before {
      content: "";
      position: absolute;
      inset: 0;
      background:
        linear-gradient(90deg, rgba(15, 118, 110, 0.04), transparent 18%, transparent 82%, rgba(220, 38, 38, 0.04)),
        linear-gradient(180deg, rgba(255, 255, 255, 0.58), rgba(255, 255, 255, 0.12));
      pointer-events: none;
    }

    .sections {
      position: relative;
      display: grid;
      gap: 22px;
      z-index: 1;
    }

    .section-card {
      position: relative;
      padding-top: 4px;
    }

    .section-card + .section-card {
      border-top: 1px solid var(--section-line);
      padding-top: 24px;
    }

    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin: 0 2px 12px;
    }

    .section-title {
      margin: 0;
      font-size: 18px;
      font-weight: 750;
      letter-spacing: -0.02em;
    }

    .section-meta {
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .stack {
      position: relative;
      display: grid;
      gap: 16px;
    }

    .sync-line {
      position: absolute;
      top: 0;
      bottom: 0;
      width: 0;
      border-left: 2px dashed var(--dash);
      pointer-events: none;
      display: none;
      transform: translateX(-50%);
      z-index: 4;
    }

    .panel {
      position: relative;
      border-radius: 22px;
      overflow: hidden;
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid rgba(255, 255, 255, 0.65);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.65);
    }

    .panel svg {
      display: block;
      width: 100%;
      height: 232px;
    }

    .legend {
      position: absolute;
      left: 18px;
      top: 14px;
      display: flex;
      align-items: baseline;
      gap: 10px;
      z-index: 3;
      pointer-events: none;
    }

    .swatch {
      width: 12px;
      height: 12px;
      border-radius: 999px;
      flex: 0 0 auto;
    }

    .trace-name {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }

    .trace-value {
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
      font-size: 13px;
    }

    .footer-note {
      margin-top: 14px;
      color: var(--muted);
      font-size: 13px;
      text-align: right;
    }

    @media (max-width: 720px) {
      .page {
        width: min(100vw - 16px, 1180px);
        margin: 12px auto 24px;
      }

      .hero {
        flex-direction: column;
        align-items: stretch;
      }

      .frame-chip {
        text-align: left;
      }

      .viewer {
        padding: 12px;
        border-radius: 22px;
      }

      .panel svg {
        height: 210px;
      }

      .legend {
        left: 14px;
        top: 12px;
      }

      .section-head {
        flex-direction: column;
        align-items: flex-start;
        gap: 4px;
      }
    }
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <div class="title-block">
        <h1>Neuron Trace Viewer</h1>
        <p>Hover anywhere on a trace to align all stacked signals and inspect the current frame.</p>
      </div>
      <div class="frame-chip">
        <span class="label">Current Frame</span>
        <span class="value" id="frame-value">--</span>
      </div>
    </section>

    <section class="viewer">
      <div class="sections" id="sections"></div>
      <div class="footer-note">Source: __TITLE__</div>
    </section>
  </main>

  <script>
    const TRACE_DATA = __DATA__;
    const COLORS = ["var(--trace-1)", "var(--trace-2)", "var(--trace-3)"];
    const VIEWBOX = { width: 1120, height: 232 };
    const PLOT = { left: 74, right: 26, top: 28, bottom: 42 };
    PLOT.width = VIEWBOX.width - PLOT.left - PLOT.right;
    PLOT.height = VIEWBOX.height - PLOT.top - PLOT.bottom;

    const sectionsRoot = document.getElementById("sections");
    const frameValue = document.getElementById("frame-value");
    let activeFrameIndex = null;

    function svgEl(tag, attrs = {}) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
      return el;
    }

    function formatNumber(value, step = null) {
      if (!Number.isFinite(value)) return "--";

      const absValue = Math.abs(value);
      const absStep = Math.abs(step || value || 1);
      if (absValue > 0 && (absValue >= 10000 || absValue < 0.001)) {
        return value.toExponential(2);
      }

      const decimals = Math.max(0, Math.min(6, Math.ceil(-Math.log10(absStep)) + 1));
      return value.toLocaleString(undefined, {
        minimumFractionDigits: 0,
        maximumFractionDigits: decimals
      });
    }

    function niceStep(range, targetTickCount = 4) {
      const roughStep = range / Math.max(targetTickCount - 1, 1);
      const magnitude = Math.pow(10, Math.floor(Math.log10(roughStep)));
      const normalized = roughStep / magnitude;
      const niceNormalized = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
      return niceNormalized * magnitude;
    }

    function yRangeForValues(values, targetTickCount = 4) {
      let min = Infinity;
      let max = -Infinity;
      values.forEach((value) => {
        if (!Number.isFinite(value)) return;
        min = Math.min(min, value);
        max = Math.max(max, value);
      });

      if (!Number.isFinite(min) || !Number.isFinite(max)) {
        min = -1;
        max = 1;
      }

      if (min === max) {
        const radius = min === 0 ? 1 : Math.abs(min) * 0.25;
        min -= radius;
        max += radius;
      }

      const rawRange = max - min;
      const pad = rawRange * 0.12;
      const paddedMin = min - pad;
      const paddedMax = max + pad;
      const step = niceStep(paddedMax - paddedMin, targetTickCount);
      const yMin = Math.floor(paddedMin / step) * step;
      const yMax = Math.ceil(paddedMax / step) * step;
      const ticks = [];

      for (let tick = yMax; tick >= yMin - step / 2; tick -= step) {
        ticks.push(Number(tick.toPrecision(12)));
      }

      return {
        yMin,
        yMax: yMax === yMin ? yMax + step : yMax,
        ticks,
        tickStep: step
      };
    }

    function scaleForTrace(values) {
      const range = yRangeForValues(values);
      const safeYMin = Number.isFinite(range.yMin) ? range.yMin : -1;
      const safeYMax = Number.isFinite(range.yMax) ? range.yMax : 1;
      const adjustedYMax = safeYMax === safeYMin ? safeYMax + 1 : safeYMax;

      return {
        yMin: safeYMin,
        yMax: adjustedYMax,
        ticks: range.ticks.length ? range.ticks : [adjustedYMax, safeYMin],
        tickStep: range.tickStep,
        x(frameIndex) {
          if (values.length === 1) return PLOT.left + PLOT.width / 2;
          return PLOT.left + (frameIndex / (values.length - 1)) * PLOT.width;
        },
        y(value) {
          return PLOT.top + ((adjustedYMax - value) / (adjustedYMax - safeYMin)) * PLOT.height;
        }
      };
    }

    function pathForTrace(values, scale) {
      return values
        .map((value, index) => `${index === 0 ? "M" : "L"} ${scale.x(index).toFixed(2)} ${scale.y(value).toFixed(2)}`)
        .join(" ");
    }

    function createPanel(trace, color, stack) {
      const panel = document.createElement("div");
      panel.className = "panel";

      const legend = document.createElement("div");
      legend.className = "legend";
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = color;
      const name = document.createElement("span");
      name.className = "trace-name";
      name.textContent = trace.name;
      const value = document.createElement("span");
      value.className = "trace-value";
      value.textContent = "value: --";
      legend.append(swatch, name, value);
      panel.appendChild(legend);

      const svg = svgEl("svg", {
        viewBox: `0 0 ${VIEWBOX.width} ${VIEWBOX.height}`,
        preserveAspectRatio: "none"
      });
      const scale = scaleForTrace(trace.values);

      scale.ticks.forEach((tick) => {
        const y = scale.y(tick);
        svg.appendChild(svgEl("line", {
          x1: PLOT.left,
          x2: VIEWBOX.width - PLOT.right,
          y1: y,
          y2: y,
          stroke: "var(--grid)",
          "stroke-width": "1"
        }));
        const label = svgEl("text", {
          x: PLOT.left - 10,
          y: y + 4,
          "text-anchor": "end",
          fill: "var(--muted)",
          "font-size": "12"
        });
        label.textContent = formatNumber(tick, scale.tickStep);
        svg.appendChild(label);
      });

      if (scale.yMin < 0 && scale.yMax > 0) {
        const zeroY = scale.y(0);
        svg.appendChild(svgEl("line", {
          x1: PLOT.left,
          x2: VIEWBOX.width - PLOT.right,
          y1: zeroY,
          y2: zeroY,
          stroke: "rgba(31, 41, 55, 0.28)",
          "stroke-width": "1.4"
        }));
      }

      svg.appendChild(svgEl("line", {
        x1: PLOT.left,
        x2: VIEWBOX.width - PLOT.right,
        y1: VIEWBOX.height - PLOT.bottom,
        y2: VIEWBOX.height - PLOT.bottom,
        stroke: "var(--axis)",
        "stroke-width": "1.5"
      }));
      svg.appendChild(svgEl("line", {
        x1: PLOT.left,
        x2: PLOT.left,
        y1: PLOT.top,
        y2: VIEWBOX.height - PLOT.bottom,
        stroke: "var(--axis)",
        "stroke-width": "1.5"
      }));

      const xTickFrames = [
        1,
        Math.round(trace.values.length * 0.25),
        Math.round(trace.values.length * 0.5),
        Math.round(trace.values.length * 0.75),
        trace.values.length
      ].filter((frame, index, arr) => frame >= 1 && arr.indexOf(frame) === index);

      xTickFrames.forEach((frame) => {
        const x = scale.x(frame - 1);
        svg.appendChild(svgEl("line", {
          x1: x,
          x2: x,
          y1: VIEWBOX.height - PLOT.bottom,
          y2: VIEWBOX.height - PLOT.bottom + 6,
          stroke: "var(--axis)",
          "stroke-width": "1"
        }));
        const label = svgEl("text", {
          x,
          y: VIEWBOX.height - 12,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": "12"
        });
        label.textContent = String(frame);
        svg.appendChild(label);
      });

      const xLabel = svgEl("text", {
        x: VIEWBOX.width - PLOT.right,
        y: VIEWBOX.height - 12,
        "text-anchor": "end",
        fill: "var(--muted)",
        "font-size": "12"
      });
      xLabel.textContent = "Frame";
      svg.appendChild(xLabel);

      svg.appendChild(svgEl("path", {
        d: pathForTrace(trace.values, scale),
        fill: "none",
        stroke: color,
        "stroke-width": "2.6",
        "stroke-linejoin": "round",
        "stroke-linecap": "round"
      }));

      const marker = svgEl("circle", {
        cx: 0,
        cy: 0,
        r: 5.2,
        fill: color,
        stroke: "white",
        "stroke-width": "2.4",
        display: "none"
      });
      svg.appendChild(marker);

      const overlay = svgEl("rect", {
        x: PLOT.left,
        y: PLOT.top,
        width: PLOT.width,
        height: PLOT.height,
        fill: "transparent",
        style: "cursor: crosshair;"
      });
      svg.appendChild(overlay);
      panel.appendChild(svg);
      stack.appendChild(panel);

      return { panel, svg, overlay, marker, value, scale, trace };
    }

    function createSection(section) {
      const card = document.createElement("section");
      card.className = "section-card";

      const head = document.createElement("div");
      head.className = "section-head";
      const title = document.createElement("h2");
      title.className = "section-title";
      title.textContent = section.title;
      const meta = document.createElement("div");
      meta.className = "section-meta";
      meta.textContent = `${section.traces.length} traces`;
      head.append(title, meta);

      const stack = document.createElement("div");
      stack.className = "stack";
      const syncLine = document.createElement("div");
      syncLine.className = "sync-line";
      stack.appendChild(syncLine);

      card.append(head, stack);
      sectionsRoot.appendChild(card);

      const charts = section.traces.map((trace, index) => createPanel(trace, COLORS[index % COLORS.length], stack));
      return { stack, syncLine, charts };
    }

    const sectionViews = TRACE_DATA.sections.map(createSection);
    const allCharts = sectionViews.flatMap((section) => section.charts);

    function updateSyncLines(frameIndex) {
      sectionViews.forEach((section) => {
        if (!section.charts.length) return;
        const firstSvgRect = section.charts[0].svg.getBoundingClientRect();
        const stackRect = section.stack.getBoundingClientRect();
        const xInView = section.charts[0].scale.x(frameIndex);
        const xInPixels = (xInView / VIEWBOX.width) * firstSvgRect.width;
        section.syncLine.style.left = `${firstSvgRect.left - stackRect.left + xInPixels}px`;
        section.syncLine.style.display = "block";
      });
    }

    function updateHover(frameIndex) {
      activeFrameIndex = frameIndex;
      frameValue.textContent = String(frameIndex + 1);
      updateSyncLines(frameIndex);
      allCharts.forEach((chart) => {
        const currentValue = chart.trace.values[frameIndex];
        chart.marker.setAttribute("cx", chart.scale.x(frameIndex));
        chart.marker.setAttribute("cy", chart.scale.y(currentValue));
        chart.marker.setAttribute("display", "block");
        chart.value.textContent = `value: ${formatNumber(currentValue, chart.scale.tickStep)}`;
      });
    }

    function hideHover() {
      activeFrameIndex = null;
      frameValue.textContent = "--";
      sectionViews.forEach((section) => {
        section.syncLine.style.display = "none";
      });
      allCharts.forEach((chart) => {
        chart.marker.setAttribute("display", "none");
        chart.value.textContent = "value: --";
      });
    }

    function frameFromEvent(event, chart) {
      const rect = chart.svg.getBoundingClientRect();
      const xInPixels = event.clientX - rect.left;
      const xInView = (xInPixels / rect.width) * VIEWBOX.width;
      const ratio = (xInView - PLOT.left) / PLOT.width;
      const clamped = Math.max(0, Math.min(1, ratio));
      return Math.round(clamped * (chart.trace.values.length - 1));
    }

    allCharts.forEach((chart) => {
      chart.overlay.addEventListener("mousemove", (event) => {
        updateHover(frameFromEvent(event, chart));
      });
      chart.overlay.addEventListener("mouseenter", (event) => {
        updateHover(frameFromEvent(event, chart));
      });
    });

    sectionViews.forEach((section) => {
      section.stack.addEventListener("mouseleave", hideHover);
    });

    window.addEventListener("resize", () => {
      if (activeFrameIndex !== null) {
        updateSyncLines(activeFrameIndex);
      }
    });
  </script>
</body>
</html>
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Generate an interactive HTML viewer for trace XLSX files.")
    parser.add_argument("--input", type=Path, default=Path("traces.xlsx"), help="Input XLSX file.")
    parser.add_argument("--output", type=Path, default=None, help="Output HTML file path.")
    return parser.parse_args()


def column_to_index(column_name):
    index = 0
    for char in column_name:
        index = index * 26 + (ord(char.upper()) - ord("A") + 1)
    return index


def is_number(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def load_shared_strings(zip_file):
    if "xl/sharedStrings.xml" not in zip_file.namelist():
        return []

    root = ET.fromstring(zip_file.read("xl/sharedStrings.xml"))
    shared_strings = []
    for item in root.findall("a:si", NS):
        shared_strings.append("".join(text.text or "" for text in item.iterfind(".//a:t", NS)))
    return shared_strings


def cell_value(cell, shared_strings):
    cell_type = cell.attrib.get("t")
    value_node = cell.find("a:v", NS)
    if value_node is None:
        return ""
    if cell_type == "s":
        return shared_strings[int(value_node.text)]
    return value_node.text


def load_sheet_rows(xlsx_path):
    with ZipFile(xlsx_path) as zip_file:
        shared_strings = load_shared_strings(zip_file)
        sheet_root = ET.fromstring(zip_file.read("xl/worksheets/sheet1.xml"))

    rows = []
    for row in sheet_root.findall(".//a:sheetData/a:row", NS):
        row_values = {}
        for cell in row.findall("a:c", NS):
            ref = cell.attrib.get("r", "")
            column = "".join(ch for ch in ref if ch.isalpha())
            row_values[column] = cell_value(cell, shared_strings)
        rows.append(row_values)
    return rows


def detect_trace_pairs(first_row):
    columns = sorted(first_row, key=column_to_index)
    trace_pairs = []
    for column in columns:
        next_column_index = column_to_index(column) + 1
        next_column = None
        for candidate in columns:
            if column_to_index(candidate) == next_column_index:
                next_column = candidate
                break
        if next_column is None:
            continue
        if not is_number(first_row[column]) and is_number(first_row[next_column]):
            trace_pairs.append((column, next_column))
    return trace_pairs


def infer_section_title(section_index, total_sections, trace_names):
    lower_names = " ".join(trace_names).lower()
    if "bg" in lower_names or "background" in lower_names:
        return "Background Traces"
    if total_sections == 1:
        return "Neuron Traces"
    if section_index == 0:
        return "Neuron Traces"
    return f"Trace Group {section_index + 1}"


def parse_workbook(xlsx_path):
    rows = load_sheet_rows(xlsx_path)
    if not rows:
        raise ValueError(f"No worksheet rows found in {xlsx_path}")

    first_row = rows[0]
    trace_pairs = detect_trace_pairs(first_row)
    if not trace_pairs:
        raise ValueError(f"Could not detect trace columns in {xlsx_path}")

    traces = []
    for name_column, value_column in trace_pairs:
        values = [float(row[value_column]) for row in rows if value_column in row and row[value_column] != ""]
        traces.append({"name": first_row[name_column], "values": values})

    frame_count = min(len(trace["values"]) for trace in traces)
    for trace in traces:
        trace["values"] = trace["values"][:frame_count]

    section_groups = [
        traces[start:start + TRACES_PER_SECTION]
        for start in range(0, len(traces), TRACES_PER_SECTION)
    ]

    sections = []
    total_sections = len(section_groups)
    for index, group in enumerate(section_groups):
        sections.append(
            {
                "title": infer_section_title(index, total_sections, [trace["name"] for trace in group]),
                "traces": group,
            }
        )

    return {
        "source": xlsx_path.name,
        "frame_count": frame_count,
        "sections": sections,
    }


def render_html(data):
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    return html.replace("__TITLE__", data["source"])


def default_output_path(input_path):
    return input_path.with_name(f"{input_path.stem}_viewer.html")


def main():
    args = parse_args()
    output_path = args.output or default_output_path(args.input)
    data = parse_workbook(args.input)
    output_path.write_text(render_html(data), encoding="utf-8")
    print(f"Wrote viewer to {output_path}")


if __name__ == "__main__":
    main()
