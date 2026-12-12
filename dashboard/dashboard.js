"use strict";

const resultsUrl = "https://github.com/Devchandrasen/cutoff-safe-counterparty-features-and-temporal-models/blob/main/results/";
const ethereumMetrics = "ethereum_56day/MASTER_EXTERNAL_RESULTS.csv";
const comparisonFeatures = [
  { key: "activity", label: "Activity only", style: "baseline" },
  { key: "activity_sna", label: "Activity + counterparty features", style: "enhanced" },
];
const windows = [
  { key: "prefix", label: "28-day prefix", style: "baseline" },
  { key: "full", label: "56-day full window", style: "enhanced" },
];
const temporalModels = [
  ["tet_activity_sna", "Full-only TET"],
  ["dual_tet_activity_sna", "Dual-horizon TET"],
  ["cons_tet_activity_sna", "Consistency TET"],
  ["pc_tet_activity_sna", "PC-TET"],
];
const models = ["XGBoost", "MLP"];
const metricTitles = { ap: "Average precision", p_at_1pct: "Precision at 1%" };
const defaultChart = "bitcoin-matched";
const charts = {
  "bitcoin-matched": {
    title: "Matched Bitcoin wallet screening", dataset: "Elliptic++ · Bitcoin",
    description: "Four-step rerun on matched test addresses with activity and cutoff-safe counterparty features.",
    kind: "comparison", csv: "../revision/bitcoin_metrics.csv", positives: "Labeled illicit",
    models: ["XGBoost", "HGB"],
  },
  "ethereum-matched": {
    title: "Matched Ethereum wallet screening", dataset: "BERT4ETH archives · Ethereum",
    description: "56-day tabular rerun on matched test addresses using the recorded execution settings.",
    kind: "comparison", csv: "../revision/ethereum_metrics.csv", positives: "Labeled phishing",
  },
  "bitcoin-wallet": {
    title: "Bitcoin wallet screening", dataset: "Elliptic++ · Bitcoin",
    description: "Feature comparison at four time steps on the chronological test set.",
    kind: "comparison", csv: "MASTER_RESULTS.csv", positives: "Labeled illicit",
  },
  "ethereum-wallet": {
    title: "Ethereum wallet screening", dataset: "BERT4ETH archives · Ethereum",
    description: "Feature comparison at 56 days on the chronological test set.",
    kind: "comparison", csv: ethereumMetrics, positives: "Labeled phishing",
  },
  "bitcoin-horizons": {
    title: "Bitcoin observation horizons", dataset: "Elliptic++ · Bitcoin",
    description: "XGBoost at four observation horizons on the same test addresses.",
    kind: "horizon", csv: "MASTER_RESULTS.csv", positives: "Labeled illicit",
  },
  "ethereum-temporal": {
    title: "Ethereum temporal models", dataset: "BERT4ETH archives · Ethereum",
    description: "Average precision for four training objectives at 28 and 56 days.",
    kind: "temporal", csv: ethereumMetrics, positives: "Labeled phishing",
  },
  "ethereum-bootstrap": {
    title: "Ethereum bootstrap intervals", dataset: "BERT4ETH archives · Ethereum",
    description: "Change in average precision after adding counterparty features, by model and seed.",
    kind: "bootstrap", csv: "ethereum_56day/paired_bootstrap.csv", positives: "Labeled phishing",
  },
  "profile-transfer": {
    title: "Real-CATS to Sup-CATS transfer", dataset: "Real-CATS and Sup-CATS · Ethereum",
    description: "Feature comparison on completed profiles from the external test set.",
    kind: "comparison", csv: "MASTER_RESULTS.csv", positives: "Labeled phishing",
  },
};

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
const chart = byId("chart");
const status = byId("status");
let activeId = "";
let downloadTable;
let lineObserver;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function metricFormatter(metric, digits = metric === "p_at_1pct" ? 1 : 3) {
  if (metric === "p_at_1pct") return (value) => `${(100 * value).toFixed(digits)}%`;
  return (value) => value.toFixed(digits);
}

function tickFormatter(metric) {
  return metricFormatter(metric, metric === "p_at_1pct" ? 0 : 2);
}

function signed(value, metric = "ap") {
  const sign = value > 0 ? "+" : value < 0 ? "−" : "";
  const magnitude = Math.abs(value);
  return metric === "p_at_1pct"
    ? `${sign}${(100 * magnitude).toFixed(1)} pp`
    : `${sign}${magnitude.toFixed(3)}`;
}

function summary(rows, metric) {
  const scores = rows.map((row) => row[metric]);
  return {
    value: scores.reduce((sum, score) => sum + score, 0) / scores.length,
    low: Math.min(...scores),
    high: Math.max(...scores),
  };
}

function axis(min, max, ticks, format, title) {
  return { ticks, format, title, position: (value) => (value - min) / (max - min) * 100 };
}

function drawLegend(series) {
  byId("legend").replaceChildren(...series.map((item) => {
    const label = element("span");
    label.append(element("i", `swatch ${item.style}`), document.createTextNode(item.label));
    return label;
  }));
}

function plotMarker(item, format, x) {
  const edge = x < 20 ? "tooltip-left" : x > 80 ? "tooltip-right" : "";
  const label = `${item.label} · ${format(item.value)}${item.detail ? ` · ${item.detail}` : ""}`;
  const button = element("button", `mark ${edge}`);
  button.type = "button";
  button.setAttribute("aria-label", label);
  button.setAttribute("aria-expanded", "false");
  button.style.left = `${x}%`;
  const hint = element("span", "tooltip", label);
  hint.setAttribute("aria-hidden", "true");
  button.append(element("i", `swatch ${item.style}`), hint);
  button.addEventListener("click", () => {
    const open = button.getAttribute("aria-expanded") === "true";
    button.setAttribute("aria-expanded", String(!open));
  });
  button.addEventListener("blur", () => button.setAttribute("aria-expanded", "false"));
  button.addEventListener("keydown", (event) => {
    if (event.key === "Escape") button.setAttribute("aria-expanded", "false");
  });
  return button;
}

function scale(axisSpec, className = "") {
  const labels = element("div", `scale ${className}`);
  labels.setAttribute("aria-hidden", "true");
  for (const value of axisSpec.ticks) {
    const label = element("span", "", axisSpec.format(value));
    label.style.left = `${axisSpec.position(value)}%`;
    labels.append(label);
  }
  return labels;
}

function dotPlot(groups, axisSpec, format, { wide = false, reference, interval = false } = {}) {
  const plot = element("div", wide ? "plot wide-labels" : "plot");
  for (const group of groups) {
    const track = element("div", "plot-track");
    const values = element("div");
    for (const tick of axisSpec.ticks) {
      const line = element("div", tick === reference ? "grid-line reference" : "grid-line");
      line.style.left = `${axisSpec.position(tick)}%`;
      track.append(line);
    }
    for (const item of group.items) {
      const lane = element("div", interval ? "plot-lane plot-lane-interval" : "plot-lane");
      if (item.low !== item.high) {
        const range = element("span", `range ${item.style}`);
        range.style.left = `${axisSpec.position(item.low)}%`;
        range.style.width = `${axisSpec.position(item.high) - axisSpec.position(item.low)}%`;
        lane.append(range);
      }
      lane.append(plotMarker(item, format, axisSpec.position(item.value)));
      track.append(lane);
      const value = element("div", `plot-value ${item.style}${interval ? " interval-value" : ""}`, format(item.value));
      value.setAttribute("aria-hidden", "true");
      values.append(value);
    }
    plot.append(element("div", "plot-label", group.label), track, values);
  }
  plot.append(element("div"), scale(axisSpec), element("div"),
    element("div"), element("div", "scale-title", axisSpec.title), element("div"));
  chart.append(plot);
}

function rangeDetail(stat, format, label) {
  return stat.low === stat.high ? "" : `${label} ${format(stat.low)} to ${format(stat.high)}`;
}

function comparison(rows, metric, id) {
  const features = id === "profile-transfer"
    ? [comparisonFeatures[0], { key: "activity_relation", label: "Activity + relationship features", style: "enhanced" }]
    : comparisonFeatures;
  const format = metricFormatter(metric);
  const labels = (charts[id].models ?? models).filter((model) => rows.some((row) => row.model === model));
  const groups = labels.map((model) => ({
    label: model,
    items: features.map((feature) => {
      const stat = summary(rows.filter((row) => row.model === model && row.feature === feature.key), metric);
      return { ...feature, ...stat, label: `${model} · ${feature.label}`, detail: rangeDetail(stat, format, "Seed range") };
    }),
  }));
  drawLegend(features);
  dotPlot(groups, axis(0, 1, [0, 0.25, 0.5, 0.75, 1], tickFormatter(metric), metricTitles[metric]), format);
  const table = groups.map(({ label, items }) => {
    const [baseline, enhanced] = items;
    return [label, baseline.value, enhanced.value, enhanced.value - baseline.value];
  });
  return {
    note: rows.length > labels.length * features.length
      ? "Markers show means across the selected seeds. Lines show the minimum and maximum seed scores."
      : "Markers show the selected seed scores.",
    columns: ["Model", ...features.map((feature) => feature.label), "Change"],
    formats: [null, format, format, (value) => signed(value, metric)], table, delta: 3,
  };
}

function horizon(rows, metric) {
  const horizons = [...new Set(rows.map((row) => row.horizon))].sort((a, b) => a - b);
  const points = comparisonFeatures.map((feature) => horizons.map((step) =>
    rows.find((row) => row.feature === feature.key && row.horizon === step)
  ));
  const time = axis(horizons[0], horizons.at(-1), horizons, String, "Observation horizon (time steps)");
  const format = metricFormatter(metric);
  const showTick = tickFormatter(metric);
  const plot = element("div", "line-plot");
  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
    const line = element("div", "line-grid");
    line.style.top = `${100 - 100 * tick}%`;
    line.append(element("span", "", showTick(tick)));
    plot.append(line);
  }
  const canvas = element("canvas", "line-canvas");
  canvas.setAttribute("aria-hidden", "true");
  plot.append(canvas);
  for (const [index, series] of points.entries()) {
    const feature = comparisonFeatures[index];
    for (const row of series) {
      if (!row) continue;
      const marker = plotMarker(
        { ...feature, label: `${row.horizon} time steps · ${feature.label}`, value: row[metric] },
        format, time.position(row.horizon),
      );
      marker.style.top = `${100 - 100 * row[metric]}%`;
      plot.append(marker);
    }
  }
  chart.append(plot, scale(time, "line-scale"), element("div", "scale-title", time.title));
  lineObserver = new ResizeObserver(() => {
    const { width, height } = plot.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const context = canvas.getContext("2d");
    context.scale(dpr, dpr);
    context.lineWidth = 2;
    for (const [index, series] of points.entries()) {
      const color = index === 0 ? "--baseline" : "--teal";
      context.strokeStyle = getComputedStyle(plot).getPropertyValue(color).trim();
      context.setLineDash(index === 0 ? [5, 4] : []);
      context.beginPath();
      let previous = false;
      for (const row of series) {
        if (!row) {
          previous = false;
          continue;
        }
        const x = width * time.position(row.horizon) / 100;
        const y = height * (1 - row[metric]);
        if (previous) context.lineTo(x, y);
        else context.moveTo(x, y);
        previous = true;
      }
      context.stroke();
    }
  });
  lineObserver.observe(plot);
  drawLegend(comparisonFeatures);
  return {
    note: `Each point is one XGBoost run at seed ${rows[0].seed}. The horizontal axis uses actual time-step spacing.`,
    columns: ["Time steps", ...comparisonFeatures.map((feature) => feature.label), "Change"],
    formats: [null, format, format, (value) => signed(value, metric)], delta: 3,
    table: horizons.map((step, index) => {
      const activity = points[0][index]?.[metric] ?? null;
      const enhanced = points[1][index]?.[metric] ?? null;
      return [step, activity, enhanced, activity !== null && enhanced !== null ? enhanced - activity : null];
    }),
  };
}

function temporal(rows, windowFilter, allRows, seed) {
  const selected = windows.filter((item) => windowFilter === "all" || item.key === windowFilter);
  const format = metricFormatter("ap");
  const groups = temporalModels.map(([key, label]) => ({
    label,
    items: selected.map((window) => {
      const stat = summary(rows.filter((row) => row.model === key && row.window === window.key), "ap");
      return { ...window, ...stat, label: `${label} · ${window.label}`, detail: rangeDetail(stat, format, "Seed range") };
    }),
  }));
  const scores = allRows.map((row) => row.ap);
  const lower = Math.max(0, Math.floor((Math.min(...scores) - 0.035) / 0.05) * 0.05);
  const upper = Math.min(1, Math.ceil((Math.max(...scores) + 0.035) / 0.05) * 0.05);
  const ticks = Array.from({ length: 5 }, (_, index) => lower + (upper - lower) * index / 4);
  drawLegend(selected);
  dotPlot(groups, axis(lower, upper, ticks, metricFormatter("ap", 2), metricTitles.ap), format, { wide: true });
  return {
    note: (seed === "all" ? "Points show seed means and lines show seed ranges. " : `Points show scores for seed ${seed}. `)
      + "Both windows use the same test addresses. The AP axis is scaled around the observed scores.",
    columns: ["Training objective", ...selected.map((item) => item.label)],
    formats: [null, ...selected.map(() => format)],
    table: groups.map((group) => [group.label, ...group.items.map((item) => item.value)]),
  };
}

function bootstrap(rows, allRows) {
  const ordered = [...rows].sort((a, b) => models.indexOf(a.model) - models.indexOf(b.model) || a.seed - b.seed);
  const divisions = 5;
  const lower = Math.min(0, ...allRows.map((row) => row.lower));
  const upper = Math.max(0, ...allRows.map((row) => row.upper));
  const step = Math.max(0.01, Math.ceil((upper - lower) / divisions * 100) / 100);
  const ticks = [];
  for (let index = Math.floor(lower / step); index <= Math.ceil(upper / step); index++) ticks.push(index * step);
  const axisSpec = axis(ticks[0] - step * 0.35, ticks.at(-1) + step * 0.35, ticks, (value) => value.toFixed(2), "Change in average precision");
  const series = models.map((label, index) => ({ label, style: index === 0 ? "enhanced" : "baseline" }));
  const groups = ordered.map((row) => {
    const label = `${row.model} · ${row.seed}`;
    return {
      label,
      items: [{
        label: `${row.model} · Seed ${row.seed}`, value: row.ap_difference,
        low: row.lower, high: row.upper, style: series.find((model) => model.label === row.model).style,
        detail: `95% interval ${signed(row.lower)} to ${signed(row.upper)}`,
      }],
    };
  });
  drawLegend(series.filter((model) => rows.some((row) => row.model === model.label)));
  dotPlot(groups, axisSpec, signed, { wide: true, reference: 0, interval: true });
  const repetitions = [...new Set(rows.map((row) => row.replicates))].join("–");
  return {
    note: `Lines show paired 95% address-bootstrap percentile intervals from ${repetitions} resamples per seed. The dashed line marks zero change.`,
    columns: ["Model", "Seed", "AP change", "95% lower", "95% upper", "Resamples"],
    formats: [null, null, signed, signed, signed, null], delta: 2,
    table: ordered.map((row) => [row.model, row.seed, row.ap_difference, row.lower, row.upper, row.replicates]),
  };
}

function renderTable(data) {
  const heading = element("tr");
  for (const name of data.columns) {
    const field = element("th", "", name);
    field.scope = "col";
    heading.append(field);
  }
  byId("values-head").replaceChildren(heading);
  byId("values-body").replaceChildren(...data.table.map((row) => {
    const tr = element("tr");
    row.forEach((value, index) => {
      const format = data.formats[index];
      const td = element(index === 0 ? "th" : "td", "", value === null ? "—" : format ? format(value) : String(value));
      if (index === 0) td.scope = "row";
      if (index === data.delta && value) td.className = value > 0 ? "increase" : "decrease";
      tr.append(td);
    });
    return tr;
  }));
}

function selectFilter(name, label, options) {
  const wrapper = element("div", "filter");
  const caption = element("label", "filter-label", label);
  const select = element("select");
  select.name = name;
  select.id = `filter-${name}`;
  caption.htmlFor = select.id;
  for (const [value, text] of options) {
    const option = element("option", "", text);
    option.value = value;
    select.append(option);
  }
  wrapper.append(caption, select);
  return wrapper;
}

function updateFilters(meta, rows) {
  byId("metric-filter").hidden = !["comparison", "horizon"].includes(meta.kind);
  document.querySelector('input[name="metric"][value="ap"]').checked = true;
  const controls = [];
  if (["comparison", "bootstrap"].includes(meta.kind)) {
    const candidates = (meta.models ?? models).filter((model) => rows.some((row) => row.model === model));
    controls.push(selectFilter("model", "Model", [["all", "All models"], ...candidates.map((model) => [model, model])]));
  }
  if (meta.kind === "temporal") {
    controls.push(selectFilter("window", "Observation window", [
      ["all", "Both windows"], ...windows.map((window) => [window.key, window.label]),
    ]));
  }
  if (meta.kind !== "horizon") {
    const seeds = [...new Set(rows.map((row) => row.seed))].sort((a, b) => a - b);
    const all = meta.kind === "bootstrap" ? "All seeds" : "Mean across seeds";
    controls.push(selectFilter("seed", "Seed", [["all", all], ...seeds.map((seed) => [seed, String(seed)])]));
  }
  byId("select-filters").replaceChildren(...controls);
}

function filterValue(name) {
  return document.querySelector(`select[name="${name}"]`)?.value ?? "all";
}

function render() {
  const meta = charts[activeId];
  const metric = document.querySelector('input[name="metric"]:checked').value;
  const model = filterValue("model");
  const seed = filterValue("seed");
  const allRows = walletResults[activeId].rows;
  const rows = allRows.filter(
    (row) => (model === "all" || row.model === model) && (seed === "all" || row.seed === Number(seed)),
  );
  lineObserver?.disconnect();
  chart.replaceChildren();
  let view;
  switch (meta.kind) {
    case "comparison": view = comparison(rows, metric, activeId); break;
    case "horizon": view = horizon(rows, metric); break;
    case "temporal": view = temporal(rows, filterValue("window"), allRows, seed); break;
    case "bootstrap": view = bootstrap(rows, allRows); break;
  }
  byId("chart-note").textContent = view.note;
  renderTable(view);
  const seedSelection = meta.kind === "horizon" ? String(rows[0].seed) : seed === "all" ? "Mean across seeds" : seed;
  downloadTable = {
    ...view, metric: meta.kind === "bootstrap" ? "AP change" : metricTitles[metric],
    seed: meta.kind === "bootstrap" ? "" : seedSelection,
  };
}

function openChart(id, focus = false) {
  const meta = charts[id];
  const { cohort, rows } = walletResults[id];
  activeId = id;
  for (const link of document.querySelectorAll(".rail nav a")) {
    if (link.hash === `#${id}`) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
  byId("total").textContent = number.format(cohort.total);
  byId("positive-label").textContent = meta.positives;
  byId("positives").textContent = number.format(cohort.positives);
  byId("budget").textContent = number.format(Math.ceil(cohort.total / 100));
  byId("dataset").textContent = meta.dataset;
  byId("chart-title").textContent = meta.title;
  byId("chart-description").textContent = meta.description;
  byId("source").href = new URL(meta.csv, resultsUrl).href;
  updateFilters(meta, rows);
  render();
  byId("results").hidden = false;
  status.hidden = true;
  if (focus) byId("chart-title").focus({ preventScroll: true });
}

function download() {
  const { columns, table, metric, seed } = downloadTable;
  const header = ["Metric", ...columns];
  if (seed) header.push("Seed selection");
  const rows = table.map((row) => [metric, ...row, ...(seed ? [seed] : [])]);
  const csv = [header, ...rows].map(
    (row) => row.map((value) => `"${String(value ?? "").replaceAll('"', '""')}"`).join(","),
  ).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = element("a");
  anchor.href = url;
  anchor.download = `${activeId}.csv`;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

try {
  const initialId = location.hash.slice(1);
  openChart(Object.hasOwn(charts, initialId) ? initialId : defaultChart);
  window.addEventListener("hashchange", () => {
    const id = location.hash.slice(1);
    if (!id && activeId !== defaultChart) openChart(defaultChart, true);
    else if (Object.hasOwn(charts, id) && id !== activeId) openChart(id, true);
  });
  document.querySelector(".filters").addEventListener("change", render);
  byId("download").addEventListener("click", download);
} catch (error) {
  status.textContent = "Chart data could not load. Refresh this page or open the results in the GitHub repository.";
  console.error(error);
}
