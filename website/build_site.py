"""build_site.py -- run ENKI from config.jsonc and build the static website.

Run:  python website/build_site.py
Then: open website/index.html  (double-click works, no server needed)

enki writes per-seat outputs to website/data/<Seat>/<date>/ENKI/ (multi-seat safe).
This script rebuilds website/index.html so its embedded <script id="enki-data"> tag
holds every seat's tables keyed by seat name; app.js switches seats with the picker.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from enki import ENKI, write_all
from enki.enki import _strip_comments
CONFIG = ROOT / "config.jsonc"
DATA_OUT = ROOT / "website" / "data"
HTML_OUT = ROOT / "website" / "index.html"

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


def seat_payload(y, cfg, res, raw: Optional[dict] = None) -> Dict[str, Any]:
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
            "electorate_name": (raw or {}).get("electorate_name"),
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


def main() -> None:
    raw = json.loads(_strip_comments(CONFIG.read_text(encoding="utf-8")))

    # Remove non-ENKI keys before passing to ENKI(x)
    x = {k: v for k, v in raw.items() if k not in ("version", "electorate_name")}
    y = ENKI(x)

    if y.forecast is None:
        raise SystemExit("ENKI produced no forecast; nothing to stage.")

    cfg = y.config
    output_root = x.get("output_root") or "website/data"

    # Write per-seat outputs to disk (multi-seat safe): website/data/<Seat>/<date>/ENKI/
    write_all(y, output_root)

    res = y.forecast
    seats = {cfg["seat_name"]: seat_payload(y, cfg, res, raw)}

    embedded: Dict[str, Any] = {"seats": seats}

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
    inline_block = "<script>" + js + "</script>\n<script id=\"enki-data\" type=\"application/json\">" + json.dumps(embedded, allow_nan=False) + "</script>"
    html = html.replace("</head>", inline_block + "\n</head>")
    HTML_OUT.write_text(html, encoding="utf-8")

    print(f"Staged {len(seats)} seat(s) -> {DATA_OUT}")
    print("Embedded multi-seat data into", HTML_OUT)


if __name__ == "__main__":
    main()
