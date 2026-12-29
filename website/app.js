const PARTY_COLORS = { ALP: "#E13940", LNP: "#0047AB", LIB: "#0047AB", NAT: "#0066CC",
                       GRN: "#104C34", ONP: "#FF8C00", OTHER: "#708090" };

let manifest, seatDraws, attribution, backtestResults, boothForecast, boothDrawsPct, boothDraws;
let boothAttribution, opvAttribution, backtestBooth, volumeDraws;
let opvBooth, opvSeat, opvPairs, opvWins, opvAffinities;
let opvSelectedPair = null;
let currentSeat = null;
let history, actuals, params, seatSummary, seatPrimarySummary;

function num(v) { if (v == null) return null; const n = Number(v); return Number.isFinite(n) ? n : null; }

function load(seatKey) {
  const tag = document.getElementById("enki-data");
  if (!tag) {
    document.getElementById("kpi-note").textContent = "Embedded data tag not found - rebuild with build_site.py.";
    return;
  }
  const embedded = JSON.parse(tag.textContent);
  const seats = embedded.seats || {};
  const seatNames = Object.keys(seats);
  if (!seatNames.length) {
    document.getElementById("kpi-note").textContent = "No seat data embedded - rebuild with build_site.py.";
    return;
  }
  if (!seatKey || !seats[seatKey]) seatKey = seatNames[0];
  const data = seats[seatKey];
  currentSeat = seatKey;

  manifest = data.manifest || {};
  seatDraws = data.seat_draws || [];
  attribution = data.attribution || [];
  backtestResults = data.backtest_results || [];
  boothForecast = data.booth_forecast || [];
  boothDrawsPct = data.booth_draws_percentiles || [];
  boothDraws = data.booth_draws || [];
  boothAttribution = data.booth_attribution || [];
  opvAttribution = data.opv_attribution || [];
  backtestBooth = data.backtest_booth_results || [];
  volumeDraws = data.volume_draws || [];
  opvBooth = data.opv_booth_2cp || [];
  opvSeat = data.opv_seat_2cp_draws || [];
  opvPairs = data.opv_finalist_pair_probs || [];
  opvWins = data.opv_win_probs || [];
  opvAffinities = data.opv_affinities || [];
  actuals = data.actual_primaries || [];
  params = data.params || [];
  seatSummary = data.seat_summary || [];
  seatPrimarySummary = data.seat_primary_summary || [];
  history = data.history || [];

  coerce(seatDraws);
  coerce(attribution);
  coerce(boothForecast);
  coerce(opvSeat);
  coerce(opvBooth);
  coerce(opvPairs);
  coerce(opvWins);
  coerce(actuals);
  coerce(params);

  setupSeatPicker(seatNames, seatKey);
  document.title = `ENKI - ${manifest.seat_name || "Seat"}`;
  render();
}

function setupSeatPicker(seatNames, selected) {
  const sel = document.getElementById("seat-picker");
  if (!sel) return;
  sel.innerHTML = "";
  seatNames.forEach(name => {
    const o = document.createElement("option");
    o.value = name;
    o.textContent = name;
    if (name === selected) o.selected = true;
    sel.appendChild(o);
  });
  sel.onchange = () => {
    currentSeat = sel.value;
    load(sel.value);
  };
  const dateEl = document.getElementById("date-picker");
  if (dateEl) {
    dateEl.innerHTML = "";
    const dates = [];
    if (manifest.prediction_date) dates.push(manifest.prediction_date);
    (history || []).forEach(r => { if (r.date && !dates.includes(r.date)) dates.push(r.date); });
    dates.forEach(d => {
      const o = document.createElement("option");
      o.value = d;
      o.textContent = d;
      if (d === manifest.prediction_date) o.selected = true;
      dateEl.appendChild(o);
    });
    dateEl.onchange = () => { /* date filter applied on next rebuild */ };
  }
}

function coerce(rows) {
  if (!rows) return;
  for (const r of rows) {
    for (const k of Object.keys(r)) {
      if (k === "booth" || k === "scenario" || k === "pair" || k === "party" || k === "winner" || k === "source" ||
          k === "candidate" || k === "basis" || k === "key" || k === "date" || k === "Unnamed: 0") continue;
      r[k] = num(r[k]);
    }
  }
}

function colorFor(party) { return PARTY_COLORS[party] || "#6b7280"; }

function renderElectorateMap() {
  const wrap = document.getElementById("electorate-map-wrap");
  const nameEl = document.getElementById("electorate-name");
  const mapDiv = document.getElementById("electorate-map");
  if (!wrap || !mapDiv) return;

  const boundary = manifest.electorate_boundary;
  const electorate = manifest.electorate_name || "Seat";
  nameEl.textContent = electorate;

  if (!boundary || !boundary.features || boundary.features.length === 0) {
    wrap.style.display = "none";
    return;
  }

  mapDiv.style.position = mapDiv.style.position || 'relative';
  mapDiv.style.height = '320px';
  mapDiv.style.width = '100%';

  const lats = [], lons = [];
  boundary.features.forEach(f => {
    const geom = f.geometry;
    function walk(coords) {
      if (Array.isArray(coords[0]) && typeof coords[0][0] === 'number') {
        coords.forEach(c => { lons.push(c[0]); lats.push(c[1]); });
      } else {
        coords.forEach(walk);
      }
    }
    walk(geom.coordinates);
  });
  const latMin = Math.min(...lats), latMax = Math.max(...lats);
  const lonMin = Math.min(...lons), lonMax = Math.max(...lons);

  try {
    const map = L.map('electorate-map', { zoomControl: true, scrollWheelZoom: false });
    L.tileLayer('https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=cb1_5wvx_1_4b82cc1d9f3dd63f80595ca0', {
      attribution: '(c) CartoDB, (c) OpenStreetMap contributors',
      maxZoom: 18,
    }).addTo(map);

    const geoJson = L.geoJSON(boundary, {
      style: { color: '#161f32', weight: 2, fillColor: '#dc2626', fillOpacity: 0.25 },
    }).addTo(map);

    map.fitBounds(geoJson.getBounds().pad(0.15));
    map.setZoom(map.getZoom() + 1);
    map.invalidateSize();
    setTimeout(() => map.invalidateSize(), 100);
    setTimeout(() => map.invalidateSize(), 500);
    setTimeout(() => map.invalidateSize(), 1000);
  } catch (e) {
    mapDiv.innerHTML = `<p class="note" style="padding:10px">Map failed to load: ${escapeHtml(e.message)}</p>`;
  }
}

function render() {
  const steps = [
    renderMeta, renderKPIs, renderElectorateMap, renderSeatPlot,
    renderAttribution, renderAttributionGlossary, renderBoothPlot, renderBoothTable,
    renderBoothAttribution, renderBoothBacktest, renderOpvAttribution, renderOpvBacktest,
    renderBoothVolume, renderBoothSwing, renderOPV, renderBacktest, renderReport,
  ];
  for (const fn of steps) {
    try { fn(); } catch (e) { console.error("ENKI render step failed:", fn.name, e); }
  }
  setupTabs();
  setupSeatAccordion();
  setupBoothAccordion();
  setupOpvAccordion();
}

function setupSeatAccordion() {
  const btn = document.getElementById("advanced-btn");
  const content = document.getElementById("advanced-content");
  if (!btn || !content) return;
  const hasAttr = attribution && attribution.length > 0;
  const hasBt = backtestResults && backtestResults.length > 0;
  btn.style.display = (hasAttr || hasBt) ? "block" : "none";
  btn.onclick = () => {
    const open = content.style.display === "block";
    content.style.display = open ? "none" : "block";
    content.classList.toggle("open", !open);
    btn.classList.toggle("open", !open);
  };
}

function renderOpvBacktest() {
  const wrap = document.getElementById("opv-backtest-wrap");
  if (!backtestResults || backtestResults.length === 0) {
    if (wrap) wrap.innerHTML = "<p class='note'>No backtest data available.</p>";
    return;
  }
  const rows = backtestResults.filter(r => r.type === "opv" && r.seat_actual != null);
  if (rows.length === 0) {
    if (wrap) wrap.innerHTML = "<p class='note'>No OPV backtest data available.</p>";
    return;
  }
  let body = "";
  for (const r of rows) {
    const inInt = r.seat_in_interval ? "yes" : "no";
    body += `<tr>
      <td>${escapeHtml(String(r.target))}</td>
      <td class="num">${escapeHtml(String(r.pair))}</td>
      <td class="num">${num(r.seat_pred_median) != null ? num(r.seat_pred_median).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_actual) != null ? num(r.seat_actual).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_error) != null ? num(r.seat_error).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_error_pct) != null ? num(r.seat_error_pct).toFixed(1) : "-"}%</td>
      <td class="num">${inInt}</td>
    </tr>`;
  }
  wrap.innerHTML = `
    <table class="attrib-table">
      <thead><tr><th>Target year</th><th>Pairing</th><th>Predicted (%)</th><th>Actual (%)</th><th>Error (pts)</th><th>Error (%)</th><th>In 90% band</th></tr></thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function setupBoothAccordion() {
  const btn = document.getElementById("advanced-booth-btn");
  const content = document.getElementById("advanced-booth-content");
  if (!btn || !content) { console.log("setupBoothAccordion: missing btn/content"); return; }
  const hasAttr = boothAttribution && boothAttribution.length > 0;
  const hasBt = backtestBooth && backtestBooth.length > 0;
  console.log("setupBoothAccordion: hasAttr=", hasAttr, "hasBt=", hasBt, "attrLen=", boothAttribution ? boothAttribution.length : 0, "btLen=", backtestBooth ? backtestBooth.length : 0);
  btn.style.display = (hasAttr || hasBt) ? "block" : "none";
  btn.onclick = () => {
    const open = content.style.display === "block";
    content.style.display = open ? "none" : "block";
    content.classList.toggle("open", !open);
    btn.classList.toggle("open", !open);
  };
}

function setupOpvAccordion() {
  const btn = document.getElementById("advanced-opv-btn");
  const content = document.getElementById("advanced-opv-content");
  if (!btn || !content) { console.log("setupOpvAccordion: missing btn/content"); return; }
  const hasAttr = opvAttribution && opvAttribution.length > 0;
  const hasBt = backtestBooth && backtestBooth.length > 0;
  console.log("setupOpvAccordion: hasAttr=", hasAttr, "hasBt=", hasBt, "attrLen=", opvAttribution ? opvAttribution.length : 0);
  btn.style.display = hasAttr ? "block" : "none";
  btn.onclick = () => {
    const open = content.style.display === "block";
    content.style.display = open ? "none" : "block";
    content.classList.toggle("open", !open);
    btn.classList.toggle("open", !open);
  };
}

function setupTabs() {
  const wrap = document.querySelector(".tabs");
  if (!wrap) { console.log("setupTabs: no .tabs wrapper"); return; }
  const btns = wrap.querySelectorAll(".tab-btn");
  const contents = wrap.querySelectorAll(".tab-content");
  console.log("setupTabs: btns=", btns.length, "contents=", contents.length);
  btns.forEach(b => {
    b.onclick = () => {
      btns.forEach(x => x.classList.remove("active"));
      contents.forEach(c => c.classList.remove("active"));
      b.classList.add("active");
      const target = document.getElementById("tab-" + b.dataset.tab);
      if (target) target.classList.add("active");
    };
  });
  const tableBtn = wrap.querySelector('.tab-btn[data-tab="booth-table"]');
  const volBtn = wrap.querySelector('.tab-btn[data-tab="booth-volume"]');
  const swgBtn = wrap.querySelector('.tab-btn[data-tab="booth-swing"]');
  const hasVol = volumeDraws && volumeDraws.length > 0;
  const hasSwg = boothForecast && boothForecast.length > 0;
  if (tableBtn) tableBtn.style.display = "inline-block";
  if (volBtn) volBtn.style.display = hasVol ? "inline-block" : "none";
  if (swgBtn) swgBtn.style.display = hasSwg ? "inline-block" : "none";
  const firstVisible = tableBtn || (hasVol ? volBtn : (hasSwg ? swgBtn : null));
  if (firstVisible) {
    btns.forEach(x => x.classList.remove("active"));
    contents.forEach(c => c.classList.remove("active"));
    firstVisible.classList.add("active");
    const target = document.getElementById("tab-" + firstVisible.dataset.tab);
    if (target) target.classList.add("active");
  }
}

function renderMeta() {
  const el = document.getElementById("meta");
  if (!el) return;
  const d = manifest.prediction_date ? new Date(manifest.prediction_date).toDateString() : "";
  el.textContent = `${manifest.seat_name || "Seat"} - ${manifest.party || "?"} primary - Election ${manifest.election_date || ""} - Predicted ${d}`;
  const sp = document.getElementById("seat-party");
  if (sp) sp.textContent = manifest.party || "?";
  const v = document.getElementById("brand-version");
  if (v) v.textContent = manifest.version ? manifest.version : "";
}

function renderKPIs() {
  const p = manifest.party;
  const vals = (seatDraws || []).map(r => num(r[p])).filter(v => v != null);
  const p50 = percentile(vals, 50);
  const p05 = percentile(vals, 5);
  const p95 = percentile(vals, 95);
  const win = opvWins ? opvWins.find(r => String(r[Object.keys(r)[0]]) === p) : null;
  const winProb = win ? num(win.probability) : null;

  const grid = document.getElementById("kpi-grid");
  if (!grid) return;
  grid.innerHTML = `
    <div class="kpi"><div class="v">${Number.isFinite(p50) ? p50.toFixed(1) : "-"}%</div><div class="l">Median seat share</div></div>
    <div class="kpi"><div class="v">${Number.isFinite(p05) && Number.isFinite(p95) ? p05.toFixed(1) + "-" + p95.toFixed(1) : "-"}%</div><div class="l">90% band (all layers)</div></div>
    <div class="kpi"><div class="v">${winProb != null ? (100 * winProb).toFixed(1) + "%" : "n/a"}</div><div class="l">P(win seat)</div></div>
    <div class="kpi"><div class="v">${manifest.onp_mode || "-"}</div><div class="l">ONP mode</div></div>
  `;
  const note = document.getElementById("kpi-note");
  if (note) note.textContent =
    `Based on ${vals.length.toLocaleString()} posterior draws. Bands computed per uncertainty layer (poll, params, tide, booth, volumes).`;
}

function percentile(a, q) { a = [...a].sort((x, y) => x - y); if (!a.length) return NaN; const i = (q / 100) * (a.length - 1); const lo = Math.floor(i), hi = Math.ceil(i); return a[lo] + (a[hi] - a[lo]) * (i - lo); }

function kde(vals, xs, bw) {
  if (!vals.length) return xs.map(() => 0);
  if (!bw) bw = Math.max(Math.sqrt(vals.reduce((s, v) => s + (v - percentile(vals, 50)) ** 2, 0) / vals.length) * Math.pow(4 / (3 * vals.length), 0.2), 0.5);
  const inv = 1 / (bw * Math.sqrt(2 * Math.PI));
  return xs.map(x => vals.reduce((s, v) => s + Math.exp(-0.5 * ((x - v) / bw) ** 2), 0) * inv / vals.length);
}

function renderSeatPlot() {
  const p = manifest.party;
  const parties = seatDraws && seatDraws.length ? Object.keys(seatDraws[0]) : [];
  const xs = Array.from({ length: 200 }, (_, i) => i * 70 / 199);
  const allOn = attribution ? attribution.find(r => r.scenario === "all layers on") : null;
  const traces = [];
  const shapes = [];
  const ann = [];
  let stats = {};

  for (const party of parties) {
    const vals = (seatDraws || []).map(r => num(r[party])).filter(v => v != null);
    if (!vals.length) continue;
    const p05 = percentile(vals, 5);
    const p50 = percentile(vals, 50);
    const p95 = percentile(vals, 95);
    stats[party] = { p05, p50, p95 };
    const isTarget = party === p;
    const y = kde(vals, xs);
    const maxY = Math.max(...y);
    const scaledY = y.map(v => v / maxY * 0.9);
    traces.push({
      x: xs, y: scaledY, type: "scatter", mode: "lines", name: party,
      line: { color: colorFor(party), width: isTarget ? 3 : 2 },
      fill: "none",
      opacity: 1,
    });
    if (isTarget) {
      if (Number.isFinite(p05)) shapes.push({ type: "line", x0: p05, x1: p05, y0: 0, y1: 1, yref: "paper", line: { color: "black", width: 2, dash: "dot" } });
      if (Number.isFinite(p95)) shapes.push({ type: "line", x0: p95, x1: p95, y0: 0, y1: 1, yref: "paper", line: { color: "black", width: 2, dash: "dot" } });
      if (Number.isFinite(p50)) shapes.push({ type: "line", x0: p50, x1: p50, y0: 0, y1: 1, yref: "paper", line: { color: "black", width: 2 } });
      if (Number.isFinite(p05)) ann.push({ x: p05, y: 1, yref: "paper", xanchor: "right", text: `p05 ${p05.toFixed(1)}%`, showarrow: false, font: { size: 10, color: "black" } });
      if (Number.isFinite(p50)) ann.push({ x: p50, y: 1, yref: "paper", xanchor: "center", text: `p50 ${p50.toFixed(1)}%`, showarrow: false, font: { size: 10, color: "black" } });
      if (Number.isFinite(p95)) ann.push({ x: p95, y: 1, yref: "paper", xanchor: "left", text: `p95 ${p95.toFixed(1)}%`, showarrow: false, font: { size: 10, color: "black" } });
    }
  }

  Plotly.newPlot("plot-seat", traces, {
    title: `Projected seat share - all parties (posterior density)`,
    xaxis: { title: "Primary vote share (%)", range: [0, 70] },
    yaxis: { title: "Relative density", showticklabels: false },
    shapes, annotations: ann,
    margin: { t: 40, b: 50, l: 50, r: 60 },
    legend: { orientation: "h", y: -0.2 },
  }, { responsive: true });

  const note = document.getElementById("kpi-note");
  if (note && stats[p]) {
    const s = stats[p];
    note.textContent = `All parties shown. Target ${p}: p05 ${s.p05.toFixed(1)}% / p50 ${s.p50.toFixed(1)}% / p95 ${s.p95.toFixed(1)}%. Bands computed per uncertainty layer (poll, params, tide, booth, volumes).`;
  }
}

function renderAttribution() {
  const rows = (attribution || []).filter(r => r.scenario !== "all layers off (point forecast)");
  const allOn = attribution ? attribution.find(r => r.scenario === "all layers on") : null;
  const base = num(allOn ? allOn.width_90 : 0);
  const wrap = document.getElementById("plot-attribution");
  if (!wrap) return;

  let body = "";
  for (const r of rows) {
    const w = num(r.width_90);
    const cutP = num(r.width_cut_pts);
    const cutC = num(r.width_cut_pct);
    body += `<tr>
      <td>${escapeHtml(r.scenario)}</td>
      <td class="num">${Number.isFinite(w) ? w.toFixed(1) : "-"}</td>
      <td class="num">${Number.isFinite(cutP) ? cutP.toFixed(2) : "-"}</td>
      <td class="num">${Number.isFinite(cutC) ? (100 * cutC).toFixed(0) : "-"}%</td>
    </tr>`;
  }

  wrap.innerHTML = `
    <div class="attrib">
      <h4 style="margin:0 0 8px 0">90% band width by uncertainty layer - primary vote seat share</h4>
      <table class="attrib-table">
        <thead><tr><th>Scenario</th><th>Band width (pts)</th><th>Band cut (pts)</th><th>Band cut (%)</th></tr></thead>
        <tbody>${body}</tbody>
      </table>
    </div>
  `;
}

function renderAttributionGlossary() {
  const glossary = [
    { term: "poll", def: "Statewide poll sampling + house error - uncertainty from the poll data itself." },
    { term: "params", def: "Posterior parameter uncertainty - how unsure the model is about beta, sigma, and other fitted parameters." },
    { term: "tide", def: "Seat-level swing step - the AR(1) / random-walk evolution of the seat's tide from last election to next." },
    { term: "booth", def: "Booth-level election noise - booth-to-booth variation not explained by statewide swing." },
    { term: "volumes", def: "Turnout / formal-vote volume uncertainty - uncertainty in how many votes each booth will cast." },
  ];
  const html = `<p class="note"><b>Uncertainty layers (primary vote seat share only):</b> ${glossary.map(g => `<b>${g.term}</b> - ${g.def}`).join(" ")}</p>`;
  const el = document.getElementById("attrib-glossary");
  if (el) el.innerHTML = html;
}

function escapeHtml(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

function renderBacktest() {
  const wrap = document.getElementById("backtest-table-wrap");
  if (!backtestResults || backtestResults.length === 0) {
    return;
  }
  const rows = backtestResults.filter(r => r.type === "primary" && r.seat_actual != null);
  if (rows.length === 0) {
    return;
  }
  let body = "";
  for (const r of rows) {
    const inInt = r.seat_in_interval ? "yes" : "no";
    body += `<tr>
      <td>${escapeHtml(String(r.target))}</td>
      <td class="num">${escapeHtml(String(r.party))}</td>
      <td class="num">${num(r.seat_pred_median) != null ? num(r.seat_pred_median).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_actual) != null ? num(r.seat_actual).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_error) != null ? num(r.seat_error).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_error_pct) != null ? num(r.seat_error_pct).toFixed(1) : "-"}%</td>
      <td class="num">${inInt}</td>
    </tr>`;
  }
  wrap.innerHTML = `
    <table class="attrib-table">
      <thead><tr><th>Target year</th><th>Party</th><th>Predicted (%)</th><th>Actual (%)</th><th>Error (pts)</th><th>Error (%)</th><th>In 90% band</th></tr></thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function renderBoothVolume() {
  const p = manifest.party;
  const draws = volumeDraws || [];
  const pct = boothDrawsPct || [];
  const boothFore = boothForecast || [];
  if (!draws.length || !pct.length || !boothFore.length) return;

  const boothNames = Object.keys(draws[0] || {}).filter(c => c !== "__proto__");
  const means = {};
  pct.forEach(r => { means[r.booth] = num(r.mean); });

  const meanVol = {};
  boothNames.forEach(b => {
    const vals = draws.map(r => num(r[b])).filter(v => v != null && v > 0);
    meanVol[b] = vals.length ? vals.reduce((a, v) => a + v, 0) / vals.length : 0;
  });

  const HIGH_VOL = 7500;
  const highBooths = boothNames.filter(b => meanVol[b] >= HIGH_VOL);
  const normBooths = boothNames.filter(b => meanVol[b] < HIGH_VOL);

  highBooths.sort((a, b) => meanVol[b] - meanVol[a]);
  normBooths.sort((a, b) => meanVol[b] - meanVol[a]);

  const spacing = 1.8;

  function buildTraces(group, xMaxLocal) {
    if (!group.length) return null;
    const n = group.length;
    const xMin = 0;
    const xs = Array.from({ length: 200 }, (_, i) => xMin + (xMaxLocal - xMin) * i / 199);
    const traces = [];
    group.forEach((booth, i) => {
      const vals = draws.map(r => num(r[booth])).filter(v => v != null && v > 0);
      if (!vals.length) return;
      const y = kde(vals, xs);
      const maxY = Math.max(...y);
      const scaled = y.map(v => v / maxY * 1.0);
      const baseline = i * spacing;

      const xPoly = [...xs, ...xs.slice().reverse()];
      const yPoly = [...scaled.map(v => baseline + v), ...xs.map(() => baseline)];

      const t = i / Math.max(n - 1, 1);
      const color = viridis(t);

      traces.push({
        x: xPoly, y: yPoly, type: "scatter", mode: "lines", name: booth,
        line: { color: color, width: 1 },
        fill: "toself", fillcolor: color,
        showlegend: false, hoverinfo: "skip",
      });

      traces.push({
        x: [xMin, xMaxLocal], y: [baseline, baseline], type: "scatter", mode: "lines",
        line: { color: "black", width: 1 }, showlegend: false, hoverinfo: "skip",
      });

      const prev = boothFore.find(r => r.booth === booth);
      const prevVol = prev ? num(prev.last_formal) : null;
      if (prevVol != null && prevVol > 0) {
        traces.push({
          x: [prevVol, prevVol], y: [baseline, baseline + 1.0], type: "scatter", mode: "lines",
          line: { color: "red", width: 1.5, dash: "dash" }, showlegend: false, hoverinfo: "skip",
        });
      }
    });
    const yAxisRange = [-0.5, n * spacing + 0.5];
    const tickVals = group.map((_, i) => i * spacing + 0.5);
    return { traces, yAxisRange, tickVals, tickText: group, n, xMax: xMaxLocal };
  }

  const normMax = normBooths.length ? Math.max(...normBooths.flatMap(b => draws.map(r => num(r[b])).filter(v => v != null && v > 0))) * 0.95 : 5000;
  const highMax = highBooths.length ? Math.max(...highBooths.flatMap(b => draws.map(r => num(r[b])).filter(v => v != null && v > 0))) * 0.95 : 5000;

  const highRes = buildTraces(highBooths, highMax);
  const normRes = buildTraces(normBooths, normMax);

  const tickFontSize = 10;

  if (normRes) {
    const el = document.getElementById("plot-booth-volume-normal");
    el.style.height = Math.max(250, normRes.n * 30) + "px";
    Plotly.newPlot("plot-booth-volume-normal", normRes.traces, {
      title: `ENKI Monte Carlo Booth Volume Distribution vs. Previous Election (&lt; 7.5k)`,
      xaxis: { title: "Forecasted Voters", range: [0, normRes.xMax] },
      yaxis: {
        title: "Booth", range: normRes.yAxisRange,
        tickmode: "array",
        tickvals: normRes.tickVals,
        ticktext: normRes.tickText,
        tickfont: { size: tickFontSize },
        zeroline: false, automargin: true,
      },
      margin: { t: 50, b: 50, l: 150, r: 40 },
      showlegend: false, hovermode: false, autosize: true,
    }, { responsive: true });
  }

  if (highRes) {
    const el = document.getElementById("plot-booth-volume-high");
    el.style.height = Math.max(250, highRes.n * 30) + "px";
    Plotly.newPlot("plot-booth-volume-high", highRes.traces, {
      title: `ENKI Monte Carlo Booth Volume Distribution vs. Previous Election (>= 7.5k)`,
      xaxis: { title: "Forecasted Voters", range: [0, highRes.xMax] },
      yaxis: {
        title: "Booth", range: highRes.yAxisRange,
        tickmode: "array",
        tickvals: highRes.tickVals,
        ticktext: highRes.tickText,
        tickfont: { size: tickFontSize },
        zeroline: false, automargin: true,
      },
      margin: { t: 50, b: 50, l: 150, r: 40 },
      showlegend: false, hovermode: false, autosize: true,
    }, { responsive: true });
  }
}

function renderBoothSwing() {
  const p = manifest.party;
  const fore = boothForecast || [];
  if (!fore.length) return;

  const rows = fore.map(r => ({
    booth: r.booth,
    mean: num(r.mean),
    last_share: num(r.last_share),
    formal_weight: num(r.formal_weight),
  })).filter(r => r.mean != null && r.last_share != null && r.formal_weight != null && r.formal_weight > 0);

  rows.forEach(r => { r.swing = r.mean - r.last_share; });

  Plotly.newPlot("plot-booth-swing", [{
    x: rows.map(r => r.formal_weight),
    y: rows.map(r => r.swing),
    mode: "markers+text",
    text: rows.map(r => r.booth),
    textposition: "top center",
    textfont: { size: 9, color: "#374151" },
    marker: { size: 8, color: "#161f32", opacity: 0.8 },
    type: "scatter",
  }], {
    title: `ENKI Expected Booth Size vs. Projected Swing from the Booth's Last Election Share - ${p}`,
    xaxis: { title: "Expected Formal Votes at Next Election (Log Scale)", type: "log" },
    yaxis: { title: "Projected Mean Share minus Last Election Share (points)", zeroline: true },
    shapes: [{
      type: "line", x0: Math.min(...rows.map(r => r.formal_weight)),
      x1: Math.max(...rows.map(r => r.formal_weight)), y0: 0, y1: 0,
      line: { color: "red", width: 1.5, dash: "dash" },
    }],
    margin: { t: 60, b: 60, l: 80, r: 40 },
    showlegend: false,
  }, { responsive: true });
}

function renderBoothAttribution() {
  const wrap = document.getElementById("booth-attribution-wrap");
  if (!boothAttribution || boothAttribution.length === 0) {
    if (wrap) wrap.innerHTML = "<p class='note'>No booth attribution data available.</p>";
    return;
  }
  const rows = boothAttribution.filter(r => r.scenario !== "all layers off (point forecast)");

  const booths = [...new Set(rows.map(r => r.booth))];
  const boothOrder = booths.sort((a, b) => {
    const aRow = rows.find(r => r.booth === a && r.scenario === "all layers on");
    const bRow = rows.find(r => r.booth === b && r.scenario === "all layers on");
    return num(bRow ? bRow.width_90 : 0) - num(aRow ? aRow.width_90 : 0);
  });
  const scenarios = [...new Set(rows.map(r => r.scenario))];
  const scenOrder = scenarios.sort((a, b) => a.localeCompare(b));
  const lookup = {};
  for (const r of rows) lookup[`${r.booth}|${r.scenario}`] = num(r.width_90);

  let head = `<th>Booth</th>`;
  for (const s of scenOrder) head += `<th class="num">${escapeHtml(s)}</th>`;
  let body = "";
  for (const b of boothOrder) {
    body += `<tr><td>${escapeHtml(String(b))}</td>`;
    for (const s of scenOrder) {
      const w = lookup[`${b}|${s}`];
      body += `<td class="num">${Number.isFinite(w) ? w.toFixed(1) : "-"}</td>`;
    }
    body += `</tr>`;
  }
  wrap.innerHTML = `
    <table class="attrib-table">
      <thead><tr>${head}</tr></thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function renderBoothBacktest() {
  const wrap = document.getElementById("booth-backtest-wrap");
  if (!backtestBooth || backtestBooth.length === 0) {
    if (wrap) wrap.innerHTML = "<p class='note'>No booth backtest data available.</p>";
    return;
  }
  const rows = backtestBooth.filter(r => r.seat_actual != null);
  if (rows.length === 0) {
    if (wrap) wrap.innerHTML = "<p class='note'>No booth backtest data available.</p>";
    return;
  }
  let body = "";
  for (const r of rows) {
    body += `<tr>
      <td>${escapeHtml(String(r.target))}</td>
      <td class="num">${escapeHtml(String(r.party))}</td>
      <td class="num">${escapeHtml(String(r.booth))}</td>
      <td class="num">${num(r.seat_pred_median) != null ? num(r.seat_pred_median).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_actual) != null ? num(r.seat_actual).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_error) != null ? num(r.seat_error).toFixed(1) : "-"}</td>
      <td class="num">${num(r.seat_error_pct) != null ? num(r.seat_error_pct).toFixed(1) : "-"}%</td>
    </tr>`;
  }
  wrap.innerHTML = `
    <table class="attrib-table">
      <thead><tr><th>Target year</th><th>Party</th><th>Booth</th><th>Predicted (%)</th><th>Actual (%)</th><th>Error (pts)</th><th>Error (%)</th></tr></thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function renderOpvAttribution() {
  const wrap = document.getElementById("opv-attribution-wrap");
  if (!opvAttribution || opvAttribution.length === 0) {
    if (wrap) wrap.innerHTML = "<p class='note'>No OPV attribution data available.</p>";
    return;
  }
  const rows = opvAttribution.filter(r => r.scenario !== "all layers off (point forecast)");
  let body = "";
  for (const r of rows) {
    const w = num(r.width_90);
    body += `<tr>
      <td>${escapeHtml(r.scenario)}</td>
      <td class="num">${Number.isFinite(w) ? w.toFixed(1) : "-"}</td>
    </tr>`;
  }
  wrap.innerHTML = `
    <table class="attrib-table">
      <thead><tr><th>Scenario</th><th>Band width (pts)</th></tr></thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function renderBoothPlot() {
  const p = manifest.party;
  const draws = boothDraws || [];
  const pct = boothDrawsPct || [];
  if (!draws.length || !pct.length) return;

  const boothNames = Object.keys(draws[0] || {}).filter(c => c !== "__proto__");
  const means = {};
  pct.forEach(r => { means[r.booth] = num(r.mean); });

  const sorted = [...boothNames].sort((a, b) => (means[b] || 0) - (means[a] || 0));
  const n = sorted.length;

  const el = document.getElementById("plot-booth");
  el.style.height = Math.max(300, n * 30) + "px";

  const xMin = 0, xMax = 70;
  const xs = Array.from({ length: 200 }, (_, i) => xMin + (xMax - xMin) * i / 199);

  const spacing = 1.8;
  const traces = [];
  const yAxisRange = [-0.5, n * spacing + 0.5];

  sorted.forEach((booth, i) => {
    const vals = draws.map(r => num(r[booth])).filter(v => v != null);
    if (!vals.length) return;
    const y = kde(vals, xs);
    const maxY = Math.max(...y);
    const scaled = y.map(v => v / maxY * 1.0);
    const baseline = i * spacing;

    const xPoly = [...xs, ...xs.slice().reverse()];
    const yPoly = [...scaled.map(v => baseline + v), ...xs.map(() => baseline)];

    const t = i / Math.max(n - 1, 1);
    const color = viridis(t);

    traces.push({
      x: xPoly, y: yPoly, type: "scatter", mode: "lines", name: booth,
      line: { color: color, width: 1 },
      fill: "toself", fillcolor: color,
      showlegend: false,
      hoverinfo: "skip",
    });

    traces.push({
      x: [xMin, xMax], y: [baseline, baseline], type: "scatter", mode: "lines",
      line: { color: "black", width: 1 }, showlegend: false, hoverinfo: "skip",
    });

    const m = means[booth] || 0;
    traces.push({
      x: [m], y: [baseline + 0.5], type: "scatter", mode: "markers",
      marker: { color: "white", size: 5, line: { color: "black", width: 1 } },
      showlegend: false, hoverinfo: "skip",
    });
  });

  Plotly.newPlot("plot-booth", traces, {
    title: `ENKI Monte Carlo ${p} Vote Share Distribution (model draws)`,
    xaxis: { title: `Forecasted ${p} Primary Vote Share (%)`, range: [xMin, xMax], tickvals: [10, 20, 30, 40, 50, 60] },
    yaxis: {
      title: "Booth",
      range: yAxisRange,
      tickmode: "array",
      tickvals: sorted.map((_, i) => i * spacing + 0.5),
      ticktext: sorted,
      tickfont: { size: 10 },
      zeroline: false,
      automargin: true,
    },
    margin: { t: 60, b: 60, l: 160, r: 40 },
    showlegend: false,
    hovermode: false,
    autosize: true,
  }, { responsive: true });
}

function kde(vals, xs, bw) {
  if (!vals.length) return xs.map(() => 0);
  const m = percentile(vals, 50);
  const s = Math.sqrt(vals.reduce((a, v) => a + (v - m) ** 2, 0) / vals.length);
  if (!bw) bw = Math.max(s * Math.pow(4 / (3 * vals.length), 0.2), 0.5);
  const inv = 1 / (bw * Math.sqrt(2 * Math.PI));
  return xs.map(x => vals.reduce((s2, v) => s2 + Math.exp(-0.5 * ((x - v) / bw) ** 2), 0) * inv / vals.length);
}

function viridis(t) {
  const c = [
    [0.267004, 0.004874, 0.329415],
    [0.282623, 0.140926, 0.457517],
    [0.253935, 0.265294, 0.529983],
    [0.206756, 0.371758, 0.553117],
    [0.163625, 0.471133, 0.558148],
    [0.134692, 0.565418, 0.547197],
    [0.127573, 0.655701, 0.519317],
    [0.155804, 0.743288, 0.477037],
    [0.229739, 0.821419, 0.414892],
    [0.356215, 0.880074, 0.336304],
    [0.565241, 0.913495, 0.245713],
    [0.827873, 0.913398, 0.143956],
    [0.993248, 0.906157, 0.143936],
  ];
  const i = Math.min(Math.floor(t * (c.length - 1)), c.length - 1);
  const frac = t * (c.length - 1) - i;
  const c0 = c[i], c1 = c[Math.min(i + 1, c.length - 1)];
  const r = Math.round((c0[0] + frac * (c1[0] - c0[0])) * 255);
  const g = Math.round((c0[1] + frac * (c1[1] - c0[1])) * 255);
  const b = Math.round((c0[2] + frac * (c1[2] - c0[2])) * 255);
  return `rgb(${r},${g},${b})`;
}

function renderBoothTable() {
  const p = manifest.party;
  const df = [...(boothForecast || [])].sort((a, b) => num(b.mean) - num(a.mean));
  const cols = ["booth", "p05", "mean", "p95", "last_share", "formal_weight"];
  let html = "<table><thead><tr>" + cols.map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
  html += df.map(r => `<tr>` + cols.map(c => `<td>${formatCell(c, r[c])}</td>`).join("") + "</tr>").join("");
  html += "</tbody></table>";
  const wrap = document.getElementById("booth-table-wrap");
  if (wrap) wrap.innerHTML = html;
}

function formatCell(c, v) {
  const n = num(v);
  if (c === "last_share" || c === "p05" || c === "mean" || c === "p95") return Number.isFinite(n) ? n.toFixed(1) + "%" : "-";
  if (c === "formal_weight") return Number.isFinite(n) ? n.toFixed(0) : "-";
  return v;
}

function renderOPV() {
  const sec = document.getElementById("opv-section");
  if (!opvSeat || !opvPairs || !opvPairs.length) { sec.style.display = "none"; return; }
  sec.style.display = "block";

  const target = manifest.party;

  const pairs = opvPairs.map(r => {
    const k = Object.values(r)[0];
    return { key: k, prob: num(r.probability) };
  }).filter(r => r.key && r.prob != null).sort((a, b) => b.prob - a.prob);

  if (pairs.length === 0) return;

  if (opvSelectedPair === null || !pairs.some(r => r.key === opvSelectedPair)) {
    const tgtPair = pairs.find(r => String(r.key).includes(target));
    opvSelectedPair = tgtPair ? tgtPair.key : pairs[0].key;
  }

  const pairLabel = opvSelectedPair;
  const [a, b] = String(pairLabel).split(" v ");

  const top2 = pairs.slice(0, 2);
  const toggleHtml = top2.map(rp => {
    const active = rp.key === pairLabel ? " active" : "";
    return `<button class="opv-toggle-btn${active}" data-pair="${escapeHtml(rp.key)}">${escapeHtml(rp.key)} <span style="font-size:0.8rem;opacity:0.7">(${Math.round(rp.prob * 100)}%)</span></button>`;
  }).join("");

  const seatPlot = document.getElementById("plot-opv-seat");
  const gridWrap = seatPlot ? seatPlot.parentElement : null;
  const existingWrap = document.getElementById("opv-toggle-wrap");
  if (existingWrap) existingWrap.remove();
  const toggleDiv = document.createElement("div");
  toggleDiv.id = "opv-toggle-wrap";
  toggleDiv.className = "opv-toggle";
  toggleDiv.innerHTML = `<div class="opv-toggle-label">Finalist pairing:</div>${toggleHtml}`;
  if (gridWrap) gridWrap.parentNode.insertBefore(toggleDiv, gridWrap);
  else seatPlot.parentNode.insertBefore(toggleDiv, seatPlot);

  toggleDiv.querySelectorAll(".opv-toggle-btn").forEach(btn => {
    btn.onclick = () => {
      opvSelectedPair = btn.getAttribute("data-pair");
      renderOPV();
    };
  });

  const colA = `${a}_2CP_pct`;
  const vals = opvSeat.filter(r => r.pair === pairLabel && num(r[colA]) != null).map(r => num(r[colA]));
  const p50 = percentile(vals, 50);
  const p05 = percentile(vals, 5);
  const p95 = percentile(vals, 95);
  const win = opvWins ? (opvWins.find(r => String(Object.values(r)[0]) === a) || {}) : {};
  const winProb = num(win.probability);

  const hist = { x: vals, type: "histogram", name: "Draws", opacity: 0.6, marker: { color: colorFor(a) }, nbinsx: 30, histnorm: "probability density" };
  const shapes = [
    { type: "line", x0: 50, x1: 50, y0: 0, y1: 1, yref: "paper", line: { color: "black", width: 2, dash: "dash" } },
  ];
  const ann = [{ x: 50, y: 1, yref: "paper", xanchor: "right", text: "50% threshold", showarrow: false, font: { size: 10 } }];
  if (Number.isFinite(p50)) {
    shapes.push({ type: "line", x0: p50, x1: p50, y0: 0, y1: 1, yref: "paper", line: { color: colorFor(a), width: 2 } });
    ann.push({ x: p50, y: 1, yref: "paper", xanchor: "center", text: `${a} p50 ${p50.toFixed(1)}%`, showarrow: false, font: { size: 10, color: colorFor(a) } });
  }
  if (winProb != null) ann.push({ x: 1, y: 1, yref: "paper", xanchor: "right", text: `P(${a} wins): ${(100 * winProb).toFixed(1)}%`, showarrow: false, font: { size: 10 } });

  Plotly.newPlot("plot-opv-seat", [hist], {
    title: `OPV seat outcome - ${pairLabel}`,
    xaxis: { title: `${a} 2CP share (%)`, range: [0, 100] },
    yaxis: { title: "Density", showticklabels: false },
    shapes, annotations: ann,
    margin: { t: 40, b: 50, l: 50, r: 20 },
  }, { responsive: true });

  const keys = opvPairs.map(r => Object.values(r)[0]);
  const probs = opvPairs.map(r => num(r.probability));
  Plotly.newPlot("plot-opv-pairs", [{
    x: keys, y: probs, type: "bar", marker: { color: keys.map(k => String(k).includes(target) ? colorFor(target) : "#9ca3af") },
    text: probs.map(pp => Number.isFinite(pp) ? (100 * pp).toFixed(1) + "%" : ""), textposition: "outside",
  }], {
    title: "Finalist pairing probability",
    xaxis: { title: "Pairing", tickangle: -15 },
    yaxis: { title: "Probability", tickformat: ".0%" },
    margin: { t: 40, b: 80, l: 50, r: 20 },
    showlegend: false,
  }, { responsive: true });

  const boothWrap = document.getElementById("plot-opv-booth");
  if (!opvBooth || !boothWrap) return;

  const aCol = `${a}_2cp_share_mean`;
  const bCol = `${b}_2cp_share_mean`;
  const hasA = opvBooth.length > 0 && opvBooth[0][aCol] != null;
  const hasB = opvBooth.length > 0 && opvBooth[0][bCol] != null;

  if (!hasA && !hasB) {
    boothWrap.innerHTML = `<p class="note">Booth-level 2CP data not available for ${a} or ${b}.</p>`;
    return;
  }

  const df = opvBooth.sort((a2, b2) => {
    const va = num(a2[aCol]) || 0;
    const vb = num(b2[aCol]) || 0;
    return vb - va;
  }).slice(0, 15);

  const traces = [];
  if (hasA) {
    traces.push({
      x: df.map(r => r.booth), y: df.map(r => num(r[aCol])), type: "bar", name: `${a} 2CP`, marker: { color: colorFor(a) },
    });
  }
  if (hasB) {
    traces.push({
      x: df.map(r => r.booth), y: df.map(r => num(r[bCol])), type: "bar", name: `${b} 2CP`, marker: { color: colorFor(b) },
    });
  }
  traces.push({
    x: df.map(r => r.booth), y: df.map(r => num(r.exhausted_share_of_total_mean)), type: "bar", name: "Exhausted", marker: { color: "#708090" },
  });

  Plotly.newPlot("plot-opv-booth", traces, {
    title: `Top booths by 2CP share - ${pairLabel}`,
    xaxis: { title: "Booth", tickangle: -45 },
    yaxis: { title: "Share of formal votes (%)", range: [0, 100] },
    barmode: "stack",
    margin: { t: 40, b: 100, l: 50, r: 40 },
  }, { responsive: true });
}

function block(title, body) {
  return `<div class="report-block"><h3>${escapeHtml(title)}</h3><div class="report-block-body">${body}</div></div>`;
}

function renderReport() {
  const box = document.getElementById("report");
  if (!box) return;
  let html = "";
  try {
    const pair = opvPairs && opvPairs.length ? Object.values(opvPairs[0])[0] : null;
    const target = manifest && manifest.party ? manifest.party : "";
    const [A, B] = String(pair || "").split(" v ");

    const winRow = opvWins ? opvWins.find(r => String(Object.values(r)[0]) === target) : null;
    const winProb = num(winRow ? winRow.probability : 0);
    const pairRow = opvPairs ? opvPairs.find(r => { const k = Object.values(r)[0]; return k === pair || k === `${B} v ${A}`; }) : null;
    const pairProb = num(pairRow ? pairRow.probability : 0);
    const getParam = (key) => { const r = params ? params.find(x => String(x.key) === key) : null; return num(r ? r.value : null); };
    const rhat = getParam("rhat_max") ?? 0;
    const ess = getParam("ess_bulk_min") ?? 0;
    const div = getParam("divergences") ?? 0;

    const winPct = Number.isFinite(winProb) ? (100 * winProb).toFixed(1) : "-";
    const kpi = `
    <div class="kpi-grid">
      <div class="kpi"><div class="v">${winPct}%</div><div class="l">${escapeHtml(target)} win probability</div></div>
      <div class="kpi"><div class="v">${Number.isFinite(pairProb) ? (100 * pairProb).toFixed(0) : "-"}%</div><div class="l">Report pairing ${escapeHtml(String(pair))}</div></div>
      <div class="kpi"><div class="v">${Number.isFinite(rhat) ? rhat.toFixed(3) : "-"}</div><div class="l">Max R-hat</div></div>
      <div class="kpi"><div class="v">${Number.isFinite(div) ? div.toFixed(0) : "-"}</div><div class="l">Divergences</div></div>
    </div>`;

    const winCallout = winPct !== "-"
      ? `<p class="note" style="text-align:center;font-size:1.25rem;font-weight:700;color:#161f32;margin:8px 0;">${escapeHtml(target)} chance of winning: <span class="ok">${winPct}%</span></p>`
      : `<p class="note" style="text-align:center;font-size:1.25rem;font-weight:700;color:#161f32;margin:8px 0;">${escapeHtml(target)} chance of winning: <span class="bad">n/a</span></p>`;

    let precinct = `<table>
      <thead><tr><th>Venue</th><th>Projected votes</th><th>${escapeHtml(target)} 2CP</th><th>90% range</th><th>Exhaustion</th><th>P(win venue)</th></tr></thead>
      <tbody>`;
    const top = opvBooth ? [...opvBooth].sort((a2, b2) => num(b2.expected_formal_votes) - num(a2.expected_formal_votes)).slice(0, 12) : [];
    for (const r of top) {
      const s = num(r && r[`${target}_2cp_share_mean`]);
      const lo = num(r && r[`${target}_2cp_p05`]);
      const hi = num(r && r[`${target}_2cp_p95`]);
      const exh = num(r && r.exhausted_share_of_total_mean);
      const pw = num(r && r[`${target}_booth_win_prob`]);
      precinct += `<tr>
        <td>${escapeHtml(String(r && r.booth))}</td>
        <td>${Number.isFinite(num(r && r.expected_formal_votes)) ? num(r.expected_formal_votes).toFixed(0) : "-"}</td>
        <td>${Number.isFinite(s) ? s.toFixed(1) : "-"}</td>
        <td>${Number.isFinite(lo) && Number.isFinite(hi) ? lo.toFixed(0) + "-" + hi.toFixed(0) : "-"}%</td>
        <td>${Number.isFinite(exh) ? exh.toFixed(1) : "-"}%</td>
        <td>${Number.isFinite(pw) ? (100 * pw).toFixed(0) : "-"}</td>
      </tr>`;
    }
    precinct += "</tbody></table>";

    let attr = `<table>
      <thead><tr><th>Scenario</th><th>Band width (pts)</th><th>Band cut vs all-layers</th></tr></thead>
      <tbody>`;
    for (const r of attribution || []) {
      if (r.scenario === "all layers off (point forecast)") continue;
      const w = num(r.width_90);
      const cut = num(r.width_cut_pct);
      attr += `<tr><td>${escapeHtml(r.scenario)}</td><td>${Number.isFinite(w) ? w.toFixed(1) : "-"}</td><td>${Number.isFinite(cut) ? (100 * cut).toFixed(0) : "-"}%</td></tr>`;
    }
    attr += "</tbody></table>";

    let aff = `<table>
      <thead><tr><th>Source</th><th>Candidate</th><th>Log affinity</th><th>SD</th><th>Basis</th></tr></thead>
      <tbody>`;
    for (const r of (opvAffinities || []).slice(0, 10)) {
      aff += `<tr><td>${escapeHtml(r.source)}</td><td>${escapeHtml(r.candidate)}</td><td>${Number.isFinite(num(r.log_affinity)) ? num(r.log_affinity).toFixed(2) : "-"}</td><td>${Number.isFinite(num(r.sd)) ? num(r.sd).toFixed(2) : "-"}</td><td>${escapeHtml(r.basis)}</td></tr>`;
    }
    aff += "</tbody></table><p class='note'>Seat-wide flows; rows without a flow table use the prior.</p>";

    html =
      block("Result", winCallout + kpi) +
      block("Precinct matrix (top 12 by projected votes)", precinct) +
      block("Uncertainty attribution", attr) +
      block("Preference affinities", aff);
  } catch (e) {
    html = `<p class="note bad">Report failed to render: ${escapeHtml(String(e))}</p>`;
    console.error("ENKI report render failed:", e);
  }
  box.innerHTML = html;
}

function renderHistory() {
  if (!actuals || !actuals.length) return;
  const parties = Object.keys(actuals[0]).filter(k => k !== "year" && k !== "formal_total");
  Plotly.newPlot("plot-history", parties.map(party => ({
    x: actuals.map(r => r.year),
    y: actuals.map(r => num(r[party])),
    type: "bar", name: party, marker: { color: colorFor(party) },
  })), {
    title: "Historical primary vote share by year",
    xaxis: { title: "Election year" },
    yaxis: { title: "Primary vote share (%)" },
    barmode: "group",
    margin: { t: 40, b: 50, l: 50, r: 20 },
  }, { responsive: true });
}


function initialSeat() {
  const m = location.search.match(/[?&]seat=([^&]+)/);
  return m ? decodeURIComponent(m[1]) : null;
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => load(initialSeat()));
} else {
  load(initialSeat());
}
