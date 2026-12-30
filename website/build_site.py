"""build_site.py -- run ENKI from config.jsonc and build the static website.

Run:  python website/build_site.py
Then: open website/index.html  (double-click works, no server needed)

enki writes per-seat outputs to website/data/<Seat>/<date>/ENKI/ (multi-seat safe).
This script rebuilds website/index.html so its embedded <script id="enki-data"> tag
holds every seat's tables keyed by seat name; app.js switches seats with the picker.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from enki import ENKI, write_all
from enki.enki import OPV_SEED_OFFSET, ModelConfig, _strip_comments, compute_opv, resolve_flows
from enki.helpers import re_slug
from situations import situations
CONFIG = ROOT / "config.jsonc"
DATA_OUT = ROOT / "website" / "data"
HTML_OUT = ROOT / "website" / "index.html"
POLLING_PLACES = ROOT / "data" / "NSW-2023-Pollingplaces.xlsx"

DATA_FILES_LABELS = (
    "seat_draws", "attribution", "backtest_results", "booth_forecast",
    "booth_draws_percentiles", "booth_draws", "booth_attribution",
    "opv_attribution", "backtest_booth_results", "volume_draws",
    "opv_booth_2cp", "opv_seat_2cp_draws", "opv_finalist_pair_probs",
    "opv_win_probs", "opv_affinities", "actual_primaries", "params",
    "seat_summary", "seat_primary_summary", "history",
)


def clean_nan(v: Any) -> Any:
    """Recursively convert NaN/Infinity/numpy scalars to JSON-safe values."""
    import math
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if (math.isnan(float(v)) or math.isinf(float(v))) else float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: clean_nan(v2) for k, v2 in v.items()}
    if isinstance(v, list):
        return [clean_nan(v2) for v2 in v]
    return v


def _series_to_records(s: Optional[pd.Series], label_key: str) -> List[Dict[str, Any]]:
    """Convert a named Series (index=label, values=prob) to [{label_key, probability}]."""
    if s is None:
        return []
    return [{label_key: str(idx), "probability": float(val)} for idx, val in s.items()]


def _booth_draws_percentiles(bd: pd.DataFrame) -> List[Dict[str, Any]]:
    rows = []
    for booth in bd.columns:
        s = bd[booth].dropna().to_numpy(dtype=float)
        if len(s) == 0:
            continue
        rows.append({
            "booth": booth,
            "mean": float(s.mean()),
            "p05": float(np.percentile(s, 5)),
            "p25": float(np.percentile(s, 25)),
            "p50": float(np.percentile(s, 50)),
            "p75": float(np.percentile(s, 75)),
            "p95": float(np.percentile(s, 95)),
            "min": float(s.min()),
            "max": float(s.max()),
        })
    return rows


BOUNDARY_URL = (
    "https://portal.spatial.nsw.gov.au/server/rest/services/"
    "NSW_Administrative_Boundaries_Theme/FeatureServer/4/query"
    "?where=1%3D1&outFields=*&f=geojson"
)
def fetch_electorate_boundary(district_name: str) -> Optional[dict]:
    """Fetch NSW electoral boundaries from Spatial Portal, filter to one district,
    save as GeoJSON under website/data/boundaries/<District>.geojson, return the GeoJSON dict."""
    try:
        nsw = gpd.read_file(BOUNDARY_URL)
        east = nsw[nsw["districtname"].str.upper() == district_name.upper()]
        if east.empty:
            print(f"No boundary found for district '{district_name}'")
            return None
        boundary_dir = ROOT / "website" / "data" / "boundaries"
        boundary_dir.mkdir(parents=True, exist_ok=True)
        out_path = boundary_dir / f"{district_name}.geojson"
        east.to_file(out_path, driver="GeoJSON")
        return json.loads(east.to_json())
    except Exception as e:
        print(f"Boundary fetch failed for '{district_name}': {e}")
        return None


def seat_payload(y, cfg, res, raw: Optional[dict] = None, electorate_boundary: Optional[dict] = None,
                 district_name: Optional[str] = None) -> Dict[str, Any]:
    """Build the JSON-serializable payload for one seat from in-memory ENKIOutput."""
    # cfg is a plain dict (ENKI serializes config to JSON in ENKIOutput.config)
    parties = list(cfg["parties"])
    pred_date = cfg["prediction_date"]
    booth_names = res.booth_names

    # actual primaries history from prepared booth data
    actuals = []
    if res.prepared_df is not None:
        for _, g in res.prepared_df.groupby("year"):
            actuals.append({
                "year": int(g["year"].iloc[0]),
                "formal_total": int(g["n"].sum()),
                **{p: int(g[f"y_{p}"].sum()) for p in parties if f"y_{p}" in g.columns},
            })

    # history row (mirrors helpers.append_history)
    hist_row = {"date": pred_date}
    for k in ("S_next", "S_next_low", "S_next_high", "beta"):
        hist_row[k] = res.params.get(k, np.nan)
    for _, r in res.seat.iterrows():
        hist_row[f"seat_{r['scenario']}"] = r["primary_share_pct"]

    payload: Dict[str, Any] = {
        "manifest": {
            "seat_name": cfg["seat_name"],
            "party": cfg["party"],
            "election_date": cfg["election_date"],
            "prediction_date": pred_date,
            "version": (raw or {}).get("version"),
            "electorate_name": district_name,
            "electorate_boundary": electorate_boundary,
            "onp_mode": cfg["onp_mode"],
        },
        "seat_draws": clean_nan(res.draws_df.to_dict(orient="records")),
        "attribution": clean_nan(res.attribution.to_dict(orient="records")) if res.attribution is not None else [],
        "booth_forecast": clean_nan(res.booth_forecast.to_dict(orient="records")),
        "booth_draws_percentiles": clean_nan(_booth_draws_percentiles(res.booth_draws_df)),
        "booth_draws": clean_nan(res.booth_draws_df.to_dict(orient="records")),
        "booth_attribution": clean_nan(res.booth_attribution.to_dict(orient="records")) if res.booth_attribution is not None else [],
        "volume_draws": clean_nan(pd.DataFrame(res.volume_matrix, columns=booth_names).to_dict(orient="records")) if res.volume_matrix is not None else [],
        "actual_primaries": clean_nan(actuals),
        "params": clean_nan([{"key": k, "value": v} for k, v in res.params.items()]),
        "seat_summary": clean_nan(res.seat.to_dict(orient="records")),
        "seat_primary_summary": clean_nan(y.seat_summary.to_dict(orient="records")),
        "history": clean_nan([hist_row]),
    }

    # backtest (primary + booth)
    bt_rows, bt_booth_rows = [], []
    for r in (y.backtest_results or []):
        common = {
            "target": r.get("target"),
            "election_date": r.get("election_date"),
            "party": r.get("party"),
            "pair": r.get("pair"),
            "type": r.get("type"),
            "seat_pred_median": r.get("seat_pred_median"),
            "seat_actual": r.get("seat_actual"),
            "seat_error": r.get("seat_error"),
            "seat_error_pct": r.get("seat_error_pct"),
            "seat_in_interval": r.get("seat_in_interval"),
        }
        if r.get("type") == "booth":
            common["booth"] = r.get("booth")
            bt_booth_rows.append(common)
        else:
            bt_rows.append(common)
    payload["backtest_results"] = clean_nan(bt_rows)
    payload["backtest_booth_results"] = clean_nan(bt_booth_rows)

    # OPV
    if res.opv is not None:
        o = res.opv
        payload["opv_attribution"] = clean_nan(res.opv_attribution.to_dict(orient="records")) if res.opv_attribution is not None else []
        payload["opv_booth_2cp"] = clean_nan(o.booth_2cp.to_dict(orient="records")) if o.booth_2cp is not None else []
        payload["opv_seat_2cp_draws"] = clean_nan(o.seat_draws.to_dict(orient="records")) if o.seat_draws is not None else []
        payload["opv_finalist_pair_probs"] = clean_nan(_series_to_records(o.pair_probs, "pair")) if o.pair_probs is not None else []
        payload["opv_win_probs"] = clean_nan(_series_to_records(o.win_probs, "party")) if o.win_probs is not None else []
        payload["opv_affinities"] = clean_nan(o.affinities.to_dict(orient="records")) if o.affinities is not None else []

    return payload


def render_html(seats: Dict[str, Any]) -> None:
    css = (ROOT / "website" / "style.css").read_text(encoding="utf-8")
    js = (ROOT / "website" / "app.js").read_text(encoding="utf-8")

    html = HTML_OUT.read_text(encoding="utf-8")
    html = re.sub(r'<script(?![\s]+src=)[\s\S]*?</script>\n?', '', html)
    html = re.sub(r'<script id="enki-data" type="application/json">.*?</script>\n?', '', html, flags=re.DOTALL)
    html = re.sub(r'\s*<script src="app\.js[^"]*"></script>\n?', '', html)
    new_html, n = re.subn(r'<style>.*?</style>', '<style>' + css + '</style>', html, flags=re.DOTALL)
    if n == 0:
        new_html = new_html.replace('<link rel="stylesheet" href="style.css">', '<style>' + css + '</style>')
    html = new_html
    # Postal, absent and similar rows have no coordinates.
    places = pd.read_excel(POLLING_PLACES).dropna(subset=["latitude", "longitude"])
    cols = ["pp_name", "premises", "address", "suburb", "district_name", "latitude", "longitude"]
    embedded = {"seats": seats, "polling_places": clean_nan(places[cols].to_dict(orient="records"))}
    inline_block = "<script>" + js + "</script>\n<script id=\"enki-data\" type=\"application/json\">" + json.dumps(embedded, allow_nan=False) + "</script>"
    html = html.replace("</head>", inline_block + "\n</head>")
    HTML_OUT.write_text(html, encoding="utf-8")


def booth_primary(output_root: str, seat_name: str, pred_date: str) -> List[Dict[str, Any]]:
    """Mean primary share per booth and party, from the draws write_all saved."""
    run_dir = ROOT / output_root / re_slug(seat_name) / pred_date / "ENKI"
    files = sorted(run_dir.glob("live_*/booth_party_draws.npz"))
    if not files:
        return []
    with np.load(files[-1]) as z:
        means = z["booth_party_draws"].mean(axis=0)
        return [{"booth": str(b), **{str(p): float(v) for p, v in zip(z["parties"], row)}}
                for b, row in zip(z["booths"], means)]


def load_run(output_root: str, seat_name: str, pred_date: str) -> Optional[tuple]:
    """(cfg, volume draws, booth primary draws, parties, booths) as saved by write_all."""
    run_dir = ROOT / output_root / re_slug(seat_name) / pred_date / "ENKI"
    files = sorted(run_dir.glob("live_*/booth_party_draws.npz"))
    if not files:
        return None
    cfg = ModelConfig(**json.loads((run_dir / "inputs_resolved.json").read_text(encoding="utf-8"))["config"])
    with np.load(files[-1]) as z, np.load(files[-1].parent / "volume_draws.npz") as v:
        return (cfg, v["V"], z["booth_party_draws"], [str(p) for p in z["parties"]], [str(b) for b in z["booths"]])


def ridges(shares: np.ndarray, names: list, booths: list) -> Dict[str, Any]:
    """Density curve, mean and p05/p95 of shares shaped (draws, booths, names)."""
    top = float(np.ceil(np.nanpercentile(shares, 99.9, axis=0).max() / 10) * 10)
    x = np.linspace(0, top, 241)
    rows = []
    for j, booth in enumerate(booths):
        curves = {}
        for k, name in enumerate(names):
            d = shares[:, j, k]
            d = d[np.isfinite(d)]  # a booth with no votes in a draw has no share
            bw = max(float(d.std()) * (4 / (3 * len(d))) ** 0.2, 0.5)
            y = np.exp(-0.5 * ((x[:, None] - d[None, :]) / bw) ** 2).sum(axis=1)
            p05, p95 = np.percentile(d, [5, 95])
            # Each curve is scaled to its own peak, as on the seat-wide plot.
            curves[name] = {"y": np.round(y / y.max(), 3).tolist(), "mean": float(d.mean()),
                            "p05": float(p05), "p95": float(p95)}
        rows.append({"booth": booth, "curves": curves})
    return {"x": np.round(x, 2).tolist(), "rows": rows}


def booth_2cp_by_pair(run: tuple, seat_name: str, reported: list) -> tuple:
    """Booth 2CP tables and curves for every finalist pairing, recounted from the saved draws of the run."""
    cfg, V, P, parties, booths = run
    o = compute_opv(V, P, parties, booths, cfg, resolve_flows(cfg), np.random.default_rng(cfg.seed + OPV_SEED_OFFSET))
    # Flow tables or code may have changed since the run; never mix two different counts on one page.
    key = next(k for k in reported[0] if k.endswith("_2cp_votes_mean"))
    recounted = dict(zip(o.booth_2cp["booth"], o.booth_2cp.get(key, [])))
    if not all(np.isclose(recounted.get(r["booth"], np.nan), r[key]) for r in reported):
        print(f"Booth 2CP recount for '{seat_name}' does not match the run; other pairings left out.")
        return {}, {}, {}
    votes = np.stack(o.booth_votes, axis=2)
    with np.errstate(invalid="ignore"):
        shares = 100.0 * votes / votes.sum(axis=2, keepdims=True)
    curves = {pair: ridges(shares[(o.seat_draws["pair"] == pair).to_numpy()], pair.split(" v ") + ["Exhausted"], booths)
              for pair in o.booth_2cp_by_pair}
    excluded = {p.upper() for p in cfg.opv_finalist_exclude}
    flows = {}
    for pair, moved in o.source_flows.items():
        a, b = pair.split(" v ")
        # Display order: catch-all buckets drop first, then the smallest party.
        out = sorted((s for s in moved if s not in (a, b)), key=lambda s: (s not in excluded, sum(moved[s])))
        flows[pair] = {"first": a, "second": b, "eliminated": out,
                       "flows": {s: [float(v) for v in moved[s]] for s in moved}}
    return {pair: clean_nan(t.to_dict(orient="records")) for pair, t in o.booth_2cp_by_pair.items()}, curves, flows


def embedded_seats() -> Dict[str, Any]:
    m = re.search(r'<script id="enki-data" type="application/json">([\s\S]*?)</script>', HTML_OUT.read_text(encoding="utf-8"))
    return json.loads(m.group(1)).get("seats", {}) if m else {}


def main() -> None:
    raw = json.loads(_strip_comments(CONFIG.read_text(encoding="utf-8")))

    # Remove non-ENKI keys before passing to ENKI(x)
    x = {k: v for k, v in raw.items() if k not in ("version", "electorate_name")}

    parser = argparse.ArgumentParser(description="Build the ENKI static website.")
    parser.add_argument("--seat", metavar="SEAT", help="Run ENKI for this seat and regenerate its data. Omit to re-render index.html from existing embedded data.")
    args = parser.parse_args()

    if args.seat:
        x["seat_name"] = args.seat
        y = ENKI(x)

        if y.forecast is None:
            raise SystemExit("ENKI produced no forecast; nothing to stage.")

        cfg = y.config
        output_root = x.get("output_root") or "website/data"

        # Electorate boundary: sample seat defaults to EAST HILLS
        district_name = raw.get("electorate_name") or (cfg["seat_name"] if cfg["seat_name"] != "sample" else "EAST HILLS")
        electorate_boundary = fetch_electorate_boundary(district_name)

        # Write per-seat outputs to disk (multi-seat safe): website/data/<Seat>/<date>/ENKI/
        write_all(y, output_root)

        res = y.forecast
        seats = embedded_seats()
        seats[cfg["seat_name"]] = seat_payload(y, cfg, res, raw, electorate_boundary, district_name)
        print(f"Staged seat {cfg['seat_name']} -> {output_root}")
    else:
        seats = embedded_seats()
        if not seats:
            raise SystemExit("No seats embedded in index.html - run with --seat <seat> first.")

    for seat in seats.values():
        m = seat["manifest"]
        rows = booth_primary(raw.get("output_root") or "website/data", m["seat_name"], m["prediction_date"])
        if rows:
            seat["booth_primary"] = rows
        reported = seat.get("opv_booth_2cp")
        run = load_run(raw.get("output_root") or "website/data", m["seat_name"], m["prediction_date"])
        if run:
            seat["booth_ridges"] = ridges(run[2], run[3], run[4])
        pairs, curves, flows = booth_2cp_by_pair(run, m["seat_name"], reported) if run and reported else ({}, {}, {})
        if pairs:
            seat["opv_booth_2cp_by_pair"] = pairs
            seat["opv_booth_ridges"] = curves
            seat["opv_flows_by_pair"] = flows
            # Only when the recount matches the run; scenarios build on that same count.
            seat["situations"] = clean_nan(situations(*run))

    render_html(seats)
    print("Rendered", HTML_OUT)


if __name__ == "__main__":
    main()
