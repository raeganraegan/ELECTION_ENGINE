"""helpers.py -- non-math: disk output for enki forecasts.

Writes <out_root>/<Seat>/<date>/ENKI/ with per-seat subdirs so multiple seats
can coexist under the same root (e.g. website/data/). Nothing here fits or
simulates; it only serializes an already-computed ENKIOutput.
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from . import enki
from .enki import ModelConfig, ENKIOutput, Forecast, jsonable

log = logging.getLogger("enki")


def output_folder(base: str, seat_name: str, pred_date: Optional[str] = None, sub: Optional[str] = None) -> Path:
    """<base>/<Seat_Name>/<YYYY-MM-DD>/[sub/]/"""
    slug = re_slug(seat_name)
    p = Path(base) / slug / (pred_date or date.today().isoformat())
    if sub:
        p = p / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def re_slug(name: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "Seat"


def save_actual_primaries(prepared: pd.DataFrame, parties: Sequence[str], folder) -> None:
    tables_dir = Path(folder) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"year": int(y), "formal_total": int(g["n"].sum()), **{p: int(g[f"y_{p}"].sum()) for p in parties}}
            for y, g in prepared.groupby("year")]
    pd.DataFrame(rows).to_csv(tables_dir / "actual_primaries.csv", index=False)


def save_run_meta(folder, cfg: ModelConfig, booths_path: str, polls_path: str) -> None:
    meta_dir = Path(folder) / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta = {"seat_name": cfg.seat_name, "party": cfg.party, "parties": list(cfg.parties),
            "prediction_date": cfg.prediction_date, "election_date": cfg.election_date,
            "booths_file": str(booths_path), "polls_file": str(polls_path),
            "onp_mode": cfg.onp_mode, "saved_at": pd.Timestamp.now().isoformat(timespec="seconds")}
    (meta_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))


def save_trace(folder, trace: dict) -> None:
    draws_dir = Path(folder) / "draws"
    tables_dir = Path(folder) / "tables"
    meta_dir = Path(folder) / "metadata"
    for d in (draws_dir, tables_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    arrays: Dict[str, np.ndarray] = {}
    scalars: Dict[str, Any] = {}
    tables: List[str] = []
    for k, v in trace.items():
        if k == "meta":
            continue
        if isinstance(v, pd.DataFrame):
            v.to_csv(tables_dir / f"trace_{k}.csv", index=False)
            tables.append(k)
        elif isinstance(v, (str, bool, int, float, np.generic)):
            scalars[k] = v.item() if isinstance(v, np.generic) else v
        else:
            arrays[k] = np.asarray(v)
    np.savez_compressed(draws_dir / "trace.npz", **arrays)
    (meta_dir / "trace_meta.json").write_text(
        json.dumps({"scalars": scalars, "tables": tables, "meta": trace.get("meta", {})}, indent=2, default=jsonable),
        encoding="utf-8")


def write_all(y: ENKIOutput, out_root: str) -> ENKIOutput:
    """Persist a finished ENKIOutput to <out_root>/<Seat>/<date>/ENKI/."""
    cfg = ModelConfig(**y.config)
    run = enki.RunOptions(**y.run)
    sources = y.data_sources
    seat_folder = output_folder(out_root, cfg.seat_name, cfg.prediction_date)
    out = seat_folder / "ENKI"
    out.mkdir(parents=True, exist_ok=True)
    y.output_dir = str(out)

    res = y.forecast
    if res is not None:
        _write_forecast(y, res, cfg, run, out, seat_folder, sources)
    if y.backtest_results:
        bt = out / "backtests"
        bt.mkdir(parents=True, exist_ok=True)
        rows = pd.DataFrame([{k: v for k, v in r.items() if k != "forecast_draws"} for r in y.backtest_results])
        rows.to_csv(bt / "backtest_results.csv", index=False)
        y.files["backtest_results"] = str(bt / "backtest_results.csv")

    (out / "inputs_resolved.json").write_text(
        json.dumps({"config": y.config, "run": y.run, "data_sources": sources}, indent=2, default=jsonable),
        encoding="utf-8")
    y.files["inputs_resolved"] = str(out / "inputs_resolved.json")

    print(f"\nFinished: seat '{cfg.seat_name}'. All outputs written to: {out}/")
    return y


def _guarded(y: ENKIOutput, name: str, fn) -> None:
    try:
        fn()
    except Exception as e:
        y.warnings.append(f"{name} failed: {e!r}")


def _write_forecast(y: ENKIOutput, res: Forecast, cfg: ModelConfig, run: enki.RunOptions,
                    out: Path, seat_folder: Path, sources: Dict[str, str]) -> None:
    live_out = out / "live_2027"
    live_out.mkdir(parents=True, exist_ok=True)
    pd.Series(res.params, name="value").rename_axis("param").to_csv(live_out / "params.csv")
    res.booths.to_csv(live_out / "booths.csv", index=False)
    res.tide.to_csv(live_out / "tide.csv", index=False)
    res.booth_forecast.to_csv(live_out / "forecast.csv", index=False)
    res.seat.to_csv(live_out / "seat.csv", index=False)
    if res.diagnostics is not None:
        res.diagnostics.to_csv(live_out / "diagnostics.csv", index=False)
    for name, table in (("uncertainty_attribution", res.attribution),
                        ("booth_uncertainty_attribution", res.booth_attribution),
                        ("opv_uncertainty_attribution", res.opv_attribution)):
        if table is not None:
            table.to_csv(live_out / f"{name}.csv", index=False)
    np.savez_compressed(live_out / "volume_draws.npz", names=np.array(res.booth_names), V=res.volume_matrix)
    np.savez_compressed(live_out / "booth_party_draws.npz", booth_party_draws=res.booth_party_draws,
                        booths=np.array(res.booth_names), parties=np.array(res.party_names))
    if res.trace:
        save_trace(out, res.trace)
        y.files["trace"] = str(out / "draws" / "trace.npz")
    save_actual_primaries(res.prepared_df, cfg.parties, out)
    save_run_meta(out, cfg, sources.get("booth_results", ""), sources.get("polls", ""))
    y.seat_summary.to_csv(out / "seat_primary_summary.csv")
    append_history(res, seat_folder, cfg.prediction_date)
    if res.opv is not None:
        _write_opv(y, res, run, out)
    y.files["forecast_dir"] = str(out)


def append_history(res: Forecast, seat_folder: Path, pred_date: str) -> Path:
    row = {"date": pred_date, **{k: res.params.get(k, np.nan) for k in ("S_next", "S_next_low", "S_next_high", "beta")}}
    for _, r in res.seat.iterrows():
        row[f"seat_{r['scenario']}"] = r["primary_share_pct"]
    path = seat_folder / "history.csv"
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["date"] != pred_date], new], ignore_index=True).sort_values("date")
    new.to_csv(path, index=False)
    return path


def _write_opv(y: ENKIOutput, res: Forecast, run: enki.RunOptions, out: Path) -> None:
    o = res.opv
    d = out / "opv"
    d.mkdir(parents=True, exist_ok=True)
    for name, table, idx in (("booth_2cp", o.booth_2cp, False), ("seat_2cp_draws", o.seat_draws, False),
                             ("finalist_pair_probs", o.pair_probs, True), ("win_probs", o.win_probs, True),
                             ("affinities", o.affinities, False)):
        table.to_csv(d / f"{name}.csv", index=idx)
        y.files[f"opv_{name}"] = str(d / f"{name}.csv")
