const PARTY_COLORS = { ALP: "#E13940", LNP: "#0047AB", LIB: "#0047AB", NAT: "#0066CC",
                       GRN: "#104C34", ONP: "#FF8C00", OTHER: "#708090", Exhausted: "#7A7A75" };

let manifest, seatDraws, attribution, backtestResults, boothForecast, boothDrawsPct, boothDraws;
let boothAttribution, opvAttribution, backtestBooth, volumeDraws;
let opvBooth, opvSeat, opvPairs, opvWins, opvAffinities;
let opvSelectedPair = null;
let currentSeat = null;
let history, actuals, params, seatSummary, seatPrimarySummary;
let electorateMaps = [];
let boothPrimary = [];
let opvBoothByPair = {};
let boothRidges = null;
let opvBoothRidges = {};
let opvFlows = {};
let situations = null;
let sa1Boundaries = null;
let pollingPlaces = [];

function num(v) { if (v == null) return null; const n = Number(v); return Number.isFinite(n) ? n : null; }

function load(seatKey) {
  const tag = document.getElementById("enki-data");
  if (!tag) {
    document.getElementById("kpi-note").textContent = "Embedded data tag not found - rebuild with build_site.py.";
    return;
  }
  const embedded = JSON.parse(tag.textContent);
  const seats = embedded.seats || {};
  pollingPlaces = embedded.polling_places || [];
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
  boothPrimary = data.booth_primary || [];
  opvBoothByPair = data.opv_booth_2cp_by_pair || {};
  boothRidges = data.booth_ridges || null;
  opvBoothRidges = data.opv_booth_ridges || {};
  opvFlows = data.opv_flows_by_pair || {};
  situations = data.situations || null;
  sa1Boundaries = data.sa1_boundaries || null;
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

  setupSeatPicker(seats, seatKey);
  document.title = `ENKI - ${seatLabel(seatKey, manifest)}`;
  render();
}

function seatLabel(key, m) {
  return key === "sample" && m && m.electorate_name ? `${m.electorate_name} (sample data)` : key;
}

function setupSeatPicker(seats, selected) {
  const sel = document.getElementById("seat-picker");
  if (!sel) return;
  sel.innerHTML = "";
  Object.keys(seats).forEach(name => {
    const o = document.createElement("option");
    o.value = name;
    o.textContent = seatLabel(name, seats[name].manifest);
    if (name === selected) o.selected = true;
    sel.appendChild(o);
  });
  sel.onchange = () => {
    currentSeat = sel.value;
    load(sel.value);
  };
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

// [lowest win probability, label, background, text], highest first.
function winBands(party, opponent) {
  return [[0.9, `Safe ${party}`, "#7f1d1d", "#fff"], [0.75, `Likely ${party}`, "#dc2626", "#fff"],
    [0.25, "Toss-up", "#facc15", "#111827"], [0, `Likely ${opponent}`, "#1e3a8a", "#fff"]];
}

// Share of ALL draws in which the party wins the booth; pairings without the party count as losses.
function boothWinProb(booth) {
  const col = `${manifest.party}_booth_win_prob`;
  const tables = Object.values(opvBoothByPair);
  if (!tables.length) return null;
  let wins = 0, draws = 0;
  for (const rows of tables) {
    const row = rows.find(r => r.booth === booth);
    if (!row) continue;
    draws += num(row.draws_in_pair) || 0;
    wins += (num(row[col]) || 0) * (num(row.draws_in_pair) || 0);
  }
  return draws ? wins / draws : null;
}

function renderWinScale() {
  const el = document.getElementById("win-scale");
  if (!el) return;
  const opponent = Object.keys(opvBooth[0] || {}).filter(k => k.endsWith("_2cp_share_mean")).map(k => k.split("_")[0]).find(p => p !== manifest.party);
  el.hidden = !Object.keys(opvBoothByPair).length;
  // Bands run highest first; the bar reads left to right from 0%.
  const bands = winBands(manifest.party, opponent || "opponent").reverse();
  el.innerHTML = `<div class="note" style="margin-bottom:4px">Ring and badge colour: chance ${escapeHtml(manifest.party)} wins the booth</div><div class="win-scale">` +
    bands.map(([min, label, color, text], i) => {
      const next = i + 1 < bands.length ? bands[i + 1][0] : 1;
      const lo = Math.round(100 * min), hi = Math.round(100 * next);
      const range = next === 1 ? `${lo}% or more` : `${lo}-${hi - 1}%`;
      return `<div style="flex:${hi - lo};background:${color};color:${text}"><b>${escapeHtml(label)}</b><br>${range}</div>`;
    }).join("") + "</div>";
}

function renderElectorateMap() {
  const wrap = document.getElementById("electorate-map-wrap");
  const nameEl = document.getElementById("electorate-name");
  if (!wrap) return;

  const boundary = manifest.electorate_boundary;
  const electorate = manifest.electorate_name || "Seat";
  nameEl.textContent = electorate;

  // Leaflet refuses to initialise a container twice (seat switching).
  electorateMaps.forEach(m => m.remove());
  electorateMaps = [];

  if (!boundary || !boundary.features || boundary.features.length === 0) {
    wrap.style.display = "none";
    return;
  }
  wrap.style.display = "";

  const places = pollingPlaces.filter(pp => pp.district_name.toUpperCase() === electorate.toUpperCase());
  drawElectorateMap("electorate-map", boundary, places, boothPrimary,
    Object.keys(boothPrimary[0] || {}).filter(k => k !== "booth"), (row, party) => num(row[party]));

  renderWinScale();

  // Booth 2CP exists for one finalist pairing; its columns name the two parties.
  const finalists = Object.keys(opvBooth[0] || {}).filter(k => k.endsWith("_2cp_share_mean")).map(k => k.split("_")[0]);
  // Shares of all formal votes, so the exhausted slice shows.
  drawElectorateMap("electorate-map-2cp", boundary, places, opvBooth, finalists.length ? [...finalists, "Exhausted"] : [], (row, party) => {
    const votes = num(row[party === "Exhausted" ? "exhausted_votes_mean" : `${party}_2cp_votes_mean`]);
    const formal = num(row.expected_formal_votes);
    return votes != null && formal > 0 ? 100 * votes / formal : null;
  });

  // The SA1 row stays hidden until a build has fetched the boundaries.
  const sa1Row = document.getElementById("sa1-row");
  if (sa1Row) sa1Row.hidden = !sa1Boundaries;
  for (const id of sa1Boundaries ? ["sa1-map", "sa1-map-2cp"] : []) {
    drawElectorateMap(id, boundary, [], [], [], null, `${sa1Boundaries.features.length} SA1 areas. Vote breakdown not calculated yet.`, true);
  }
}

function drawElectorateMap(id, boundary, places, rows, parties, share, emptyText = "No booth projections for this map.", sa1Map = false) {
  const mapDiv = document.getElementById(id);
  const key = document.getElementById(`${id}-key`);
  if (!mapDiv) return;
  if (key) key.innerHTML = parties.length
    ? parties.map(p => `<span class="swatch" style="background:${colorFor(p)}"></span>${escapeHtml(p)}`).join("")
    : emptyText;
  const finalist = Object.keys(opvBooth[0] || {}).filter(k => k.endsWith("_2cp_share_mean")).map(k => k.split("_")[0]).find(p => p !== manifest.party);
  const bands = winBands(manifest.party, finalist || "opponent");

  try {
    const map = L.map(id, { zoomControl: true, scrollWheelZoom: false });
    electorateMaps.push(map);
    L.tileLayer('https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=cb1_5wvx_1_4b82cc1d9f3dd63f80595ca0', {
      attribution: '(c) CartoDB, (c) OpenStreetMap contributors',
      maxZoom: 18,
    }).addTo(map);

    if (sa1Map && sa1Boundaries) {
      L.geoJSON(sa1Boundaries, {
        attribution: 'SA1 boundaries (c) ABS, CC BY 4.0',
        // Transparent fill keeps each SA1 hoverable.
        style: { color: '#4b5563', weight: 0.8, fillOpacity: 0 },
        onEachFeature: (feature, layer) => {
          const code = Object.entries(feature.properties || {}).find(([k]) => /^sa1_code/i.test(k));
          if (code) layer.bindTooltip(`SA1 ${escapeHtml(code[1])}`);
        },
      }).addTo(map);
    }

    const geoJson = L.geoJSON(boundary, {
      style: sa1Map
        ? { color: '#161f32', weight: 2.5, fill: false }
        : { color: '#161f32', weight: 2, fillColor: '#dc2626', fillOpacity: 0.1 },
    }).addTo(map);

    const bounds = geoJson.getBounds();
    // Booths with no location (pre-poll, declarations) sit west of the bottom-left corner.
    const area = geoJson.getBounds();
    const height = area.getNorth() - area.getSouth(), width = area.getEast() - area.getWest();
    const offMap = places.length ? boothForecast.filter(r => !places.some(pp => pp.pp_name === r.booth)).map((r, i) => ({
      pp_name: r.booth, offMap: true,
      latitude: area.getSouth() + height * (0.1 + 0.3 * i), longitude: area.getWest() - width * 0.18,
    })) : [];
    // Pie area is proportional to the booth's expected formal votes.
    const votesFor = name => num((boothForecast.find(r => r.booth === name) || {}).formal_weight);
    const maxVotes = Math.max(1, ...places.map(pp => votesFor(pp.pp_name) || 0));
    [...places, ...offMap].forEach(pp => {
      bounds.extend([pp.latitude, pp.longitude]);
      const votes = votesFor(pp.pp_name);
      // Off-map pies are not to scale: pre-poll would dwarf every booth.
      const size = pp.offMap ? 64 : Math.round(Math.max(10, 44 * Math.sqrt((votes || 0) / maxVotes)));
      const row = rows.find(r => r.booth === pp.pp_name) || {};
      const shares = parties.map(p => [p, share(row, p)]).filter(([, v]) => v != null);
      let at = 0;
      const stops = shares.map(([p, v]) => `${colorFor(p)} ${at}% ${at += v}%`);
      const fill = stops.length ? `conic-gradient(${stops.join(",")})` : "#9ca3af";
      const lines = [pp.premises, [pp.address, pp.suburb].filter(Boolean).join(", "),
        votes != null ? `Expected formal votes: ${Math.round(votes).toLocaleString()}` : null,
        ...(shares.length ? shares.map(([p, v]) => `${p} ${v.toFixed(1)}%${votes != null ? ` (${Math.round(votes * v / 100).toLocaleString()} votes)` : ""}`) : ["No projection"])];
      const win = boothWinProb(pp.pp_name);
      let ring = "", badge = "";
      if (win != null) {
        const [, label, color, text] = bands.find(([min]) => Math.round(100 * win) / 100 >= min);
        const pct = win > 0.99 ? ">99%" : `${Math.round(100 * win)}%`;
        ring = `;box-shadow:0 0 0 3px ${color}`;
        badge = `<span class="win-badge" style="background:${color};color:${text}">${pct}</span>`;
        lines.push(`${manifest.party} wins this booth: ${pct} (${label})`);
      }
      const icon = L.divIcon({ className: "", iconSize: [size, size], html: `${pp.offMap ? `<span class="pin-name">${escapeHtml(pp.pp_name)}<br>${votes != null ? Math.round(votes).toLocaleString() : "-"} votes, not to scale</span>` : ""}<div class="pie-pin" style="width:${size}px;height:${size}px;background:${fill}${ring}"></div>${badge}` });
      // Small pies sit on top so a big neighbour cannot hide them.
      L.marker([pp.latitude, pp.longitude], { icon, title: pp.pp_name, zIndexOffset: -size * 1000 })
        .bindPopup(`<b>${escapeHtml(pp.pp_name)}</b><br>${lines.filter(Boolean).map(escapeHtml).join("<br>")}`)
        .addTo(map);
    });

    map.fitBounds(bounds.pad(0.05));
    setTimeout(() => map.invalidateSize(), 100);
  } catch (e) {
    mapDiv.innerHTML = `<p class="note" style="padding:10px">Map failed to load: ${escapeHtml(e.message)}</p>`;
  }
}

function render() {
  const steps = [
    renderMeta, renderKPIs, renderElectorateMap, renderSeatPlot,
    renderAttribution, renderAttributionGlossary, renderBoothPlot, renderBoothTable,
    renderBoothAttribution, renderBoothBacktest, renderOpvAttribution, renderOpvBacktest,
    renderBoothVolume, renderBoothSwing, renderOPV, renderBacktest, renderReport, renderFlows, renderSituations,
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
  el.textContent = `${seatLabel(currentSeat, manifest)} - ${manifest.party || "?"} primary - Election ${manifest.election_date || ""} - Predicted ${d}`;
  const sp = document.getElementById("seat-party");
  if (sp) sp.textContent = manifest.party || "?";
  const v = document.getElementById("brand-version");
  if (v) v.textContent = manifest.version ? manifest.version : "";
}

function getParam(key) {
  const r = (params || []).find(x => String(x.key) === key);
  return num(r ? r.value : null);
}

function renderKPIs() {
  const p = manifest.party;
  const vals = (seatDraws || []).map(r => num(r[p])).filter(v => v != null);
  const p50 = percentile(vals, 50);
  const p05 = percentile(vals, 5);
  const p95 = percentile(vals, 95);
  const win = opvWins ? opvWins.find(r => String(r[Object.keys(r)[0]]) === p) : null;
  const winProb = win ? num(win.probability) : null;

  // 2CP band is for one opponent only: the party's most likely finalist pairing.
  const pair = (opvPairs || []).filter(r => String(r.pair).split(" v ").includes(p))
    .sort((a, b) => b.probability - a.probability)[0];
  const opponent = pair ? pair.pair.split(" v ").find(x => x !== p) : null;
  const tcp = pair ? opvSeat.filter(r => r.pair === pair.pair).map(r => num(r[`${p}_2CP_pct`])).filter(v => v != null) : [];
  const tcpBand = tcp.length ? `${percentile(tcp, 5).toFixed(1)}-${percentile(tcp, 95).toFixed(1)}%` : "n/a";

  const grid = document.getElementById("kpi-grid");
  if (!grid) return;
  grid.innerHTML = `
    <div class="kpi"><div class="v">${Number.isFinite(p50) ? p50.toFixed(1) : "-"}%</div><div class="l">${escapeHtml(p)} median primary vote</div></div>
    <div class="kpi"><div class="v">${Number.isFinite(p05) && Number.isFinite(p95) ? p05.toFixed(1) + "-" + p95.toFixed(1) : "-"}%</div><div class="l">${escapeHtml(p)} primary 90% band</div></div>
    <div class="kpi"><div class="v">${tcpBand}</div><div class="l">${escapeHtml(p)} 2CP 90% band${opponent ? " v " + escapeHtml(opponent) : ""}</div></div>
    <div class="kpi"><div class="v">${winProb != null ? (100 * winProb).toFixed(1) + "%" : "n/a"}</div><div class="l">${escapeHtml(p)} wins seat</div></div>
  `;
  const note = document.getElementById("kpi-note");
  if (note) note.textContent =
    `Based on ${vals.length.toLocaleString()} posterior draws.`;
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

  for (const party of parties) {
    const vals = (seatDraws || []).map(r => num(r[party])).filter(v => v != null);
    if (!vals.length) continue;
    const p05 = percentile(vals, 5);
    const p50 = percentile(vals, 50);
    const p95 = percentile(vals, 95);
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
      <td class="num">${Number.isFinite(cutC) ? cutC.toFixed(0) : "-"}%</td>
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
    { term: "onp", def: "One Nation entry - how far the seat's ONP share may sit from the statewide ONP poll." },
  ];
  const html = `<p class="note"><b>Uncertainty layers (primary vote seat share only):</b> ${glossary.map(g => `<b>${g.term}</b> - ${g.def}`).join(" ")}</p>`;
  const el = document.getElementById("attrib-glossary");
  if (el) el.innerHTML = html;
}

function escapeHtml(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

function renderBacktest() {
  const wrap = document.getElementById("backtest-table-wrap");
  const rows = (backtestResults || []).filter(r => r.type === "primary" && r.seat_actual != null);
  if (rows.length === 0) {
    wrap.innerHTML = "<p class='note'>No backtest data available.</p>";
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

  // reduce, not Math.max(...all): spreading every draw overflows the call stack.
  const maxDraw = group => group.reduce((m, b) => draws.reduce((m2, r) => Math.max(m2, num(r[b]) || 0), m), 0);
  const normMax = normBooths.length ? maxDraw(normBooths) * 0.95 : 5000;
  const highMax = highBooths.length ? maxDraw(highBooths) * 0.95 : 5000;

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

function fade(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${alpha})`;
}

function drawRidges(el, data, lead, title, xTitle) {
  Plotly.purge(el);
  el.innerHTML = "";
  if (!data) {
    el.style.height = "auto";
    el.innerHTML = "<p class='note'>No booth distributions for this seat.</p>";
    return;
  }

  const { x } = data;
  // Plotly draws upwards from the bottom, so ascending order puts the best booth on top.
  const rows = [...data.rows].sort((a, b) => a.curves[lead].mean - b.curves[lead].mean);
  const spacing = 1.25;
  const traces = [];

  // Upper rows go first so each row is drawn in front of the one above it.
  for (let i = rows.length - 1; i >= 0; i--) {
    const base = i * spacing;
    traces.push({ x: [x[0], x[x.length - 1]], y: [base, base], type: "scatter", mode: "lines",
      line: { color: "#9ca3af", width: 1 }, showlegend: false, hoverinfo: "skip" });
    for (const [party, c] of Object.entries(rows[i].curves)) {
      traces.push({
        x: [...x, ...x.slice().reverse()], y: [...c.y.map(v => base + v), ...x.map(() => base)],
        type: "scatter", mode: "lines", name: party, legendgroup: party, showlegend: i === rows.length - 1,
        line: { color: colorFor(party), width: party === lead ? 2 : 1 },
        fill: "toself", fillcolor: fade(colorFor(party), 0.35), hoverinfo: "skip",
      });
    }
    const entries = Object.entries(rows[i].curves);
    traces.push({
      x: entries.map(([, c]) => c.mean), y: entries.map(() => base), type: "scatter", mode: "markers",
      marker: { color: entries.map(([p]) => colorFor(p)), size: 8, line: { color: "#fff", width: 1 } },
      hovertext: entries.map(([p, c]) => `${rows[i].booth}<br>${p} mean ${c.mean.toFixed(1)}% (p05-p95 ${c.p05.toFixed(1)}-${c.p95.toFixed(1)}%)`),
      hoverinfo: "text", showlegend: false,
    });
  }

  el.style.height = Math.max(400, rows.length * 75 + 130) + "px";
  Plotly.newPlot(el.id, traces, {
    title,
    xaxis: { title: xTitle, range: [x[0], x[x.length - 1]], side: "bottom" },
    yaxis: {
      range: [-0.25, rows.length * spacing + 0.1], tickmode: "array",
      tickvals: rows.map((_, i) => i * spacing + 0.4), ticktext: rows.map(r => r.booth),
      tickfont: { size: 11 }, zeroline: false, showgrid: false, automargin: true,
    },
    margin: { t: 80, b: 50, l: 160, r: 30 },
    legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom" },
    hovermode: "closest",
    autosize: true,
  }, { responsive: true });
}

function renderBoothPlot() {
  const el = document.getElementById("plot-booth");
  if (el) drawRidges(el, boothRidges, manifest.party, "Booth primary vote distributions - all parties", "Primary vote share (%)");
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
  const labels = ["Booth", `${p} low (p05)`, `${p} mean`, `${p} high (p95)`, `${p} last election`, "Expected formal votes"];
  let html = "<table><thead><tr>" + labels.map(c => `<th>${escapeHtml(c)}</th>`).join("") + "</tr></thead><tbody>";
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
  const pairDraws = opvSeat.filter(r => r.pair === pairLabel);
  const winProb = pairDraws.length ? pairDraws.filter(r => r.winner === a).length / pairDraws.length : null;

  const hist = { x: vals, type: "histogram", name: "Draws", opacity: 0.6, marker: { color: colorFor(a) }, nbinsx: 30, histnorm: "probability density" };
  const shapes = [
    { type: "line", x0: 50, x1: 50, y0: 0, y1: 1, yref: "paper", line: { color: "black", width: 2, dash: "dash" } },
  ];
  const ann = [{ x: 50, y: 1, yref: "paper", xanchor: "right", text: "50% threshold", showarrow: false, font: { size: 10 } }];
  if (Number.isFinite(p50)) {
    shapes.push({ type: "line", x0: p50, x1: p50, y0: 0, y1: 1, yref: "paper", line: { color: colorFor(a), width: 2 } });
    ann.push({ x: p50, y: 1, yref: "paper", xanchor: "center", text: `${a} p50 ${p50.toFixed(1)}%`, showarrow: false, font: { size: 10, color: colorFor(a) } });
  }
  if (winProb != null) ann.push({ x: 1, y: 1, yref: "paper", xanchor: "right", text: `${a} wins ${(100 * winProb).toFixed(1)}% of this pairing`, showarrow: false, font: { size: 10 } });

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

  renderSankey(pairLabel);

  const boothWrap = document.getElementById("plot-opv-booth");
  if (!boothWrap) return;

  const lead = a === target || b !== target ? a : b;
  drawRidges(boothWrap, opvBoothRidges[pairLabel], lead,
    `Booth 2CP distributions - ${pairLabel} (${pairDraws.length.toLocaleString()} draws)`, "Share of formal votes (%)");
}

// Seat-wide votes from first preferences to the final two, one eliminated party per column.
function renderSankey(pairLabel) {
  const el = document.getElementById("plot-opv-sankey");
  const note = document.getElementById("opv-sankey-note");
  if (!el) return;
  const d = opvFlows[pairLabel];
  el.style.display = d ? "block" : "none";
  if (note) note.textContent = "";
  if (!d) return;

  const { first: a, second: b, eliminated, flows } = d;
  const total = Object.values(flows).reduce((s, f) => s + f[0] + f[1] + f[2], 0);
  const share = v => 100 * v / total;
  const tone = name => colorFor(name);
  const nodes = { label: [], color: [], x: [], y: [] };
  const links = { source: [], target: [], value: [], color: [] };
  const link = (source, target, value, color) => {
    links.source.push(source); links.target.push(target); links.value.push(value); links.color.push(fade(color, 0.45));
  };

  const held = { [a]: share(flows[a][0]), [b]: share(flows[b][1]), Exhausted: 0 };
  eliminated.forEach(p => { held[p] = share(flows[p][0] + flows[p][1] + flows[p][2]); });
  let previous = {};
  for (let stage = 0; stage <= eliminated.length; stage++) {
    const gone = stage ? eliminated[stage - 1] : null;
    if (gone) {
      held[a] += share(flows[gone][0]);
      held[b] += share(flows[gone][1]);
      held.Exhausted += share(flows[gone][2]);
    }
    const names = [a, b, ...eliminated.slice(stage), ...(stage ? ["Exhausted"] : [])];
    const current = {};
    let above = 0;
    names.forEach(name => {
      current[name] = nodes.label.length;
      nodes.label.push(`${name} ${held[name].toFixed(1)}%`);
      nodes.color.push(tone(name));
      nodes.x.push(0.001 + 0.998 * stage / eliminated.length);
      nodes.y.push(Math.min(0.999, Math.max(0.001, (above + held[name] / 2) / 112)));
      above += held[name] + 12 / names.length;
    });
    if (gone) {
      Object.keys(previous).filter(n => n !== gone).forEach(n => {
        // What the party already held carries across; new transfers are drawn separately.
        const added = n === a ? share(flows[gone][0]) : n === b ? share(flows[gone][1]) : n === "Exhausted" ? share(flows[gone][2]) : 0;
        link(previous[n], current[n], held[n] - added, tone(n));
      });
      [[a, 0], [b, 1], ["Exhausted", 2]].forEach(([n, i]) => link(previous[gone], current[n], share(flows[gone][i]), tone(n)));
    }
    previous = current;
  }

  Plotly.newPlot("plot-opv-sankey", [{
    type: "sankey", arrangement: "snap", valueformat: ".1f", valuesuffix: "% of formal",
    node: { ...nodes, pad: 14, thickness: 14 }, link: links,
  }], {
    title: `Where votes go - ${pairLabel}`,
    annotations: ["First preferences", ...eliminated.map(p => `${p} out`)].map((text, i) => ({
      text, x: i / eliminated.length, y: 1.02, xref: "paper", yref: "paper", showarrow: false, yanchor: "bottom",
      xanchor: i === 0 ? "left" : i === eliminated.length ? "right" : "center", font: { size: 11 },
    })),
    margin: { t: 70, b: 20, l: 10, r: 10 },
  }, { responsive: true });

  const tcp = 100 * held[a] / (held[a] + held[b]);
  if (note) note.textContent =
    `Seat-wide averages for this pairing: ${a} ${tcp.toFixed(1)}% to ${b} ${(100 - tcp).toFixed(1)}% two-candidate-preferred. ` +
    "Each eliminated party's votes go straight to where they finally end up; hops through other parties are not shown, and the elimination order is illustrative.";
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
    const rhat = getParam("rhat_max");
    const ess = getParam("ess_bulk_min");
    const div = getParam("divergences");

    const winPct = Number.isFinite(winProb) ? (100 * winProb).toFixed(1) : "-";
    const kpi = `
    <div class="kpi-grid">
      <div class="kpi"><div class="v">${winPct}%</div><div class="l">${escapeHtml(target)} win probability</div></div>
      <div class="kpi"><div class="v">${Number.isFinite(pairProb) ? (100 * pairProb).toFixed(0) : "-"}%</div><div class="l">Report pairing ${escapeHtml(String(pair))}</div></div>
      <div class="kpi"><div class="v">${Number.isFinite(rhat) ? rhat.toFixed(3) : "-"}</div><div class="l">Max R-hat</div></div>
      <div class="kpi"><div class="v">${Number.isFinite(ess) ? ess.toFixed(0) : "-"}</div><div class="l">Min effective sample size</div></div>
      <div class="kpi"><div class="v">${Number.isFinite(div) ? div.toFixed(0) : "-"}</div><div class="l">Divergences</div></div>
    </div>`;

    const winCallout = winPct !== "-"
      ? `<p class="note" style="text-align:center;font-size:1.25rem;font-weight:700;color:#161f32;margin:8px 0;">${escapeHtml(target)} chance of winning: <span class="ok">${winPct}%</span></p>`
      : `<p class="note" style="text-align:center;font-size:1.25rem;font-weight:700;color:#161f32;margin:8px 0;">${escapeHtml(target)} chance of winning: <span class="bad">n/a</span></p>`;

    html = block("Result", winCallout + kpi);
  } catch (e) {
    html = `<p class="note bad">Report failed to render: ${escapeHtml(String(e))}</p>`;
    console.error("ENKI report render failed:", e);
  }
  box.innerHTML = html;
}

// Where each eliminated party's votes end up, for every finalist pairing.
function renderFlows() {
  const wrap = document.getElementById("flows-wrap");
  if (!wrap) return;
  const pairs = Object.entries(opvFlows);
  wrap.style.display = pairs.length ? "block" : "none";
  if (!pairs.length) return;

  const cols = [...new Set(pairs.flatMap(([, d]) => [d.first, d.second])), "Exhausted"];
  const rows = [], z = [];
  for (const [pair, d] of pairs) {
    const to = [d.first, d.second, "Exhausted"];
    for (const source of [...d.eliminated].reverse()) {
      const f = d.flows[source], total = f[0] + f[1] + f[2];
      if (!total) continue;
      rows.push(`${pair}: ${source}`);
      z.push(cols.map(c => to.includes(c) ? 100 * f[to.indexOf(c)] / total : null));
    }
  }
  const annotations = z.flatMap((row, i) => row.map((v, j) => v == null ? null : {
    x: cols[j], y: rows[i], text: `${v.toFixed(0)}%`, showarrow: false,
    font: { size: 12, color: v > 60 ? "#ffffff" : "#0b0b0b" },
  }).filter(Boolean));

  const el = document.getElementById("plot-flows");
  el.style.height = `${110 + 30 * rows.length}px`;
  Plotly.newPlot(el, [{
    type: "heatmap", x: cols, y: rows, z, zmin: 0, zmax: 100, xgap: 2, ygap: 2, hoverongaps: false,
    colorscale: [[0, "#cde2fb"], [1, "#0d366b"]], colorbar: { ticksuffix: "%" },
    hovertemplate: "%{y} to %{x}: %{z:.1f}%<extra></extra>",
  }], {
    title: "Vote flows by finalist pairing",
    annotations,
    xaxis: { title: "Votes end up with" },
    yaxis: { autorange: "reversed", automargin: true },
    margin: { t: 40, b: 50, l: 150, r: 20 },
  }, { responsive: true });
}

function renderSituations() {
  const wrap = document.getElementById("situations-wrap");
  if (!wrap) return;
  wrap.style.display = situations ? "block" : "none";
  if (!situations) return;
  const s = situations, base = s.base;
  const pct = v => `${(100 * v).toFixed(0)}%`;
  const range = l => Math.max(...l.cases.map(c => c.win)) - Math.min(...l.cases.map(c => c.win));
  const worst = l => l.cases.reduce((a, c) => c.win < a.win ? c : a);
  const best = l => l.cases.reduce((a, c) => c.win > a.win ? c : a);
  const levers = [...s.levers].sort((a, b) => range(b) - range(a));
  const threats = [...levers.map(worst), ...s.combined].filter(c => c.win < base.win).sort((a, b) => a.win - b.win);

  const tipping = s.tipping.map(t => t.points == null
    ? `<li>Moving even ${s.breakeven_max} pts from ${escapeHtml(t.from)} to ${escapeHtml(t.to)} does not change the favourite.</li>`
    : `<li><b>${t.points.toFixed(1)} pts</b> moving from ${escapeHtml(t.from)} to ${escapeHtml(t.to)} makes it a coin flip.</li>`).join("");
  document.getElementById("situations-text").innerHTML =
    `<p>Today: <b>${escapeHtml(s.party)} wins ${pct(base.win)}</b> of draws, and ${base.exhausted.toFixed(0)}% of formal votes exhaust.</p>` +
    `<p>Of ${s.booth_total} booths: <b>${base.likely} likely ${escapeHtml(s.party)}</b>, <b>${base.tossup} toss-up</b>, <b>${base.against} likely ${escapeHtml(s.opponent)}</b>.</p>` +
    (levers.length ? `<p>Moves the result most: <b>${escapeHtml(levers[0].label)}</b> (${pct(worst(levers[0]).win)} to ${pct(best(levers[0]).win)}).</p>` : "") +
    (tipping ? `<p style="margin-bottom:0">${base.win >= 0.5 ? `Where ${escapeHtml(s.party)} stops being favourite` : `What would make ${escapeHtml(s.party)} favourite`}:</p><ul>${tipping}</ul>` : "");

  const side = (name, color, pick) => ({
    type: "bar", orientation: "h", name, marker: { color }, base: levers.map(() => 100 * base.win),
    y: levers.map(l => l.label), x: levers.map(l => 100 * (pick(l).win - base.win)),
    hovertext: levers.map(l => `${pick(l).what}: ${pct(pick(l).win)}`), hoverinfo: "text",
  });
  Plotly.newPlot("plot-levers", [side("Hurts", "#b91c1c", worst), side("Helps", "#15803d", best)], {
    title: `What moves ${s.party}'s win chance`,
    barmode: "overlay",
    xaxis: { title: `${s.party} win chance (%)` },
    yaxis: { autorange: "reversed", automargin: true },
    shapes: [{ type: "line", x0: 100 * base.win, x1: 100 * base.win, y0: 0, y1: 1, yref: "paper", line: { color: "black", width: 1.5 } }],
    margin: { t: 40, b: 50, l: 200, r: 30 },
    legend: { orientation: "h", y: -0.2 },
  }, { responsive: true });

  const rows = threats.map(c => `<tr><td>${escapeHtml(c.what)}</td><td>${pct(c.win)}</td><td>${(100 * (c.win - base.win)).toFixed(0)} pts</td><td>${c.tcp == null ? "-" : c.tcp.toFixed(1) + "%"}</td><td>${c.likely} / ${c.tossup} / ${c.against}</td></tr>`).join("");
  document.getElementById("situations-threats").innerHTML =
    `<h4 style="margin:12px 0 6px 0">What lowers ${escapeHtml(s.party)}'s chances, worst first</h4>
     <table><thead><tr><th>Situation</th><th>Win chance</th><th>Change</th><th>Median 2CP v ${escapeHtml(s.opponent)}</th><th>Booths: likely ${escapeHtml(s.party)} / toss-up / likely ${escapeHtml(s.opponent)}</th></tr></thead><tbody>${rows}</tbody></table>`;

  Plotly.newPlot("plot-exhaustion", Object.entries(s.sweep.lines).map(([name, wins]) => ({
    type: "scatter", mode: "lines+markers", name,
    x: s.sweep.rates.map(r => 100 * r), y: wins.map(w => 100 * w),
    line: { color: PARTY_COLORS[name] || "#111827", dash: PARTY_COLORS[name] ? "solid" : "dash" },
  })), {
    title: `${s.party} win chance by assumed exhaustion rate`,
    xaxis: { title: "Share of that party's voters who exhaust (%)", range: [0, 100] },
    yaxis: { title: `${s.party} win chance (%)` },
    margin: { t: 40, b: 50, l: 60, r: 20 },
    legend: { orientation: "h", y: -0.25 },
  }, { responsive: true });

  const assumed = Object.entries(s.sweep.assumed).map(([k, v]) => `${k} ${pct(v)}`).join(", ");
  document.getElementById("situations-note").textContent =
    `Currently assumed exhaustion: ${assumed}.${s.sweep.no_table.length ? ` No flow table for ${s.sweep.no_table.join(", ")}: those rates are model guesses.` : ""} Each situation recounts the same draws with that one change, moving every booth by the same amount. These are what-ifs, not forecasts, and the chart ranges are judgement calls.`;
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
