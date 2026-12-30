"""What-if scenarios: recount a run's saved draws with assumptions changed.

Every scenario uses the run's own preference count and random seed, so the only
difference from the headline is the assumption that was changed.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from enki.enki import OPV_SEED_OFFSET, compute_opv, resolve_flows

# How far each assumption is moved in the "what moves the result" chart. Judgement calls: edit freely.
HEAD_TO_HEAD_PTS = 2    # primary points between the two finalists
THIRD_PARTY_PTS = 3     # primary points between your party and each other party
OPPONENT_PTS = 4        # primary points between the opponent and the largest other party
EXHAUST_STEP = 0.20     # exhaustion rate, either side of the current assumption
SPLIT_STEP = 0.15       # share of preferencing voters picking your party, either side
# 0% and 100% are left out: a zero flow breaks the log-odds maths and gives spurious results.
SWEEP = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
BREAKEVEN_MAX = 20.0    # primary points
LIKELY = 0.75           # booth win chance below this (either way) is a toss-up; matches the map bands in app.js


def clip(x: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, x))


def set_exhaustion(flows: dict, source: str, rate: float) -> dict:
    """How often `source` voters exhaust, keeping who the rest prefer."""
    out = {pair: dict(rows) for pair, rows in flows.items()}
    for rows in out.values():
        if source in rows:
            a, b, _ = rows[source]
            scale = (1 - rate) / (a + b)
            rows[source] = [a * scale, b * scale, rate]
    return out


def set_split(flows: dict, key: str, source: str, toward: str, share: float) -> dict:
    """Of `source` voters who preference, the share going to `toward`. Exhaustion is unchanged."""
    out = {pair: dict(rows) for pair, rows in flows.items()}
    a, b, e = out[key][source]
    first = share if key.split("_vs_")[0] == toward else 1 - share
    out[key][source] = [(a + b) * first, (a + b) * (1 - first), e]
    return out


def transfer(P: np.ndarray, names: list, src: str, dst: str, pts: float) -> np.ndarray:
    """Move primary points from `src` to `dst` in every booth and draw (negative moves them back)."""
    if pts < 0:
        src, dst, pts = dst, src, -pts
    out = P.copy()
    i, j = names.index(src), names.index(dst)
    moved = np.minimum(out[:, :, i], pts)
    out[:, :, i] -= moved
    out[:, :, j] += moved
    return out


def situations(cfg: Any, V: np.ndarray, P: np.ndarray, names: list, booths: list) -> Optional[Dict[str, Any]]:
    party = cfg.party.upper()
    flows = resolve_flows(cfg)

    def recount(P_, flows_):
        return compute_opv(V, P_, names, booths, cfg, flows_, np.random.default_rng(cfg.seed + OPV_SEED_OFFSET))

    start = recount(P, flows)
    # The opponent is whoever the party most often meets in the final two.
    pair = next((label for label in start.pair_probs.index if party in label.split(" v ")), None)
    if pair is None:
        return None
    opponent = next(n for n in pair.split(" v ") if n != party)

    def count(P_=P, flows_=flows) -> Dict[str, Any]:
        o = recount(P_, flows_)
        tcp = o.seat_draws.loc[o.seat_draws["pair"] == pair, f"{party}_2CP_pct"]
        # Booth win chance over all draws; pairings without the party count as losses.
        col = f"{party}_booth_win_prob"
        wins = sum(t[col].fillna(0).to_numpy() * t["draws_in_pair"].to_numpy()
                   for t in o.booth_2cp_by_pair.values() if col in t.columns)
        chance = np.round(wins / len(o.seat_draws), 2)
        likely, against = int((chance >= LIKELY).sum()), int((chance < 1 - LIKELY).sum())
        return {"win": float(o.win_probs.get(party, 0.0)),
                "tcp": float(tcp.median()) if len(tcp) else None,
                "likely": likely, "against": against, "tossup": len(booths) - likely - against,
                "exhausted": float(o.seat_draws["exhausted_pct_formal"].mean())}

    # Current preference assumption for each other party: [to party, to opponent, exhausted].
    key = next((k for k in (f"{party}_vs_{opponent}", f"{opponent}_vs_{party}") if k in flows), f"{party}_vs_{opponent}")
    ordered = key == f"{party}_vs_{opponent}"
    odds = {(r.source, r.candidate): r.odds_vs_exhaust for r in start.affinities.itertuples()}
    sources = [n for n in names if n not in (party, opponent)]
    current, no_table = {}, []
    for n in sources:
        row = flows.get(key, {}).get(n)
        if row:
            current[n] = (row[0], row[1], row[2]) if ordered else (row[1], row[0], row[2])
        else:
            a, b = odds[n, party], odds[n, opponent]
            current[n] = (a / (1 + a + b), b / (1 + a + b), 1 / (1 + a + b))
            no_table.append(n)

    def with_rows(flows_: dict, source: str) -> dict:
        """Make sure the final pairing has a row for `source`, so a scenario can change it."""
        if source in flows_.get(key, {}):
            return flows_
        a, b, e = current[source]
        return {**flows_, key: {**flows_.get(key, {}), source: [a, b, e] if ordered else [b, a, e]}}

    def exhaust(flows_: dict, source: str, rate: float) -> dict:
        return set_exhaustion(with_rows(flows_, source), source, rate)

    def split(flows_: dict, source: str, share: float) -> dict:
        return set_split(with_rows(flows_, source), key, source, party, share)

    def swing(a: str, b: str, pts: float) -> tuple:
        return (f"Primary vote: {a} vs {b}", [
            (f"{pts} pts move {a} to {b}", count(P_=transfer(P, names, a, b, pts))),
            (f"{pts} pts move {b} to {a}", count(P_=transfer(P, names, b, a, pts)))])

    # Catch-all buckets cannot be finalists and are not a party to swing votes with.
    excluded = {e.upper() for e in cfg.opv_finalist_exclude}
    size = {n: float(P[:, :, names.index(n)].mean()) for n in sources}
    thirds = sorted((n for n in sources if n not in excluded), key=size.get, reverse=True)
    main = thirds[0] if thirds else None

    levers = [swing(party, opponent, HEAD_TO_HEAD_PTS)]
    levers += [swing(party, n, THIRD_PARTY_PTS) for n in thirds]
    if main:
        levers.append(swing(opponent, main, OPPONENT_PTS))
    for n in sources:
        a, b, e = current[n]
        levers.append((f"{n} exhaustion", [
            (f"{r:.0%} of {n} voters exhaust", count(flows_=exhaust(flows, n, r)))
            for r in (clip(e - EXHAUST_STEP, 0.1, 0.9), clip(e + EXHAUST_STEP, 0.1, 0.9))]))
        mine = a / (a + b)
        levers.append((f"{n} preference direction", [
            (f"{m:.0%} of preferencing {n} voters pick {party}", count(flows_=split(flows, n, m)))
            for m in (clip(mine - SPLIT_STEP, 0.05, 0.95), clip(mine + SPLIT_STEP, 0.05, 0.95))]))

    combined = []
    if main:
        home = transfer(P, names, main, opponent, OPPONENT_PTS)
        home_flows = split(exhaust(flows, main, 0.5), main, 0.25)
        combined.append((f"{opponent} wins over {main} voters: {OPPONENT_PTS} pts move to {opponent}, "
                         f"the rest preference {opponent} 3:1, 50% exhaust", count(home, home_flows)))
        # The other party whose preferences currently help most.
        helper = max(sources, key=lambda n: size[n] * (current[n][0] - current[n][1]))
        if current[helper][0] > current[helper][1]:
            rate = clip(current[helper][2] + 0.3, 0.1, 0.9)
            combined.append((f"{helper} voters just vote 1: {rate:.0%} exhaust",
                             count(flows_=exhaust(flows, helper, rate))))
            combined.append((f"Bad night: both of the above, plus {HEAD_TO_HEAD_PTS} pts move {party} to {opponent}",
                             count(transfer(home, names, party, opponent, HEAD_TO_HEAD_PTS),
                                   exhaust(home_flows, helper, rate))))

    base = count()
    ahead = base["win"] >= 0.5

    def breakeven(src: str, dst: str) -> Optional[float]:
        """Smallest primary transfer that changes which side of 50% the win chance is on."""
        lo, hi = 0.0, BREAKEVEN_MAX
        if (count(P_=transfer(P, names, src, dst, hi))["win"] >= 0.5) == ahead:
            return None
        for _ in range(8):
            mid = (lo + hi) / 2
            same = (count(P_=transfer(P, names, src, dst, mid))["win"] >= 0.5) == ahead
            lo, hi = (mid, hi) if same else (lo, mid)
        return hi

    moves = [(party, opponent)] + ([(main, opponent)] if main else []) + [(party, n) for n in thirds]
    if not ahead:
        moves = [(dst, src) for src, dst in moves]
    tipping = [(src, dst, breakeven(src, dst)) for src, dst in moves]

    sweep = {n: [count(flows_=exhaust(flows, n, r))["win"] for r in SWEEP] for n in sources}
    everyone = []
    for r in SWEEP:
        f = flows
        for n in sources:
            f = exhaust(f, n, r)
        everyone.append(count(flows_=f)["win"])
    sweep["All of them together"] = everyone

    return {"party": party, "opponent": opponent, "base": base, "booth_total": len(booths),
            "levers": [{"label": label, "cases": [{"what": w, **r} for w, r in cases]} for label, cases in levers],
            "combined": [{"what": w, **r} for w, r in combined],
            "tipping": [{"from": s, "to": d, "points": p} for s, d, p in tipping], "breakeven_max": BREAKEVEN_MAX,
            "sweep": {"rates": list(SWEEP), "lines": sweep,
                      "assumed": {n: current[n][2] for n in sources}, "no_table": no_table}}
