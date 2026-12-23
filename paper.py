"""AI_DAFA v2: paper-trading CLI. No real money is staked anywhere in this project.

  python paper.py signals    fair odds, minimum +3% EV prices, log paper signals
  python paper.py today      upcoming open picks in IST with min odds & Kelly stake
  python paper.py close      snapshot near-closing prices for open signals
  python paper.py settle     fill results and P/L (football-data + Odds API + ESPN)
  python paper.py report     ROI, closing-line value, and live-board audit
  python paper.py alerts     live pressure radar (information only)
  python paper.py log-live   paper-log a live alert with the odds you saw
  python paper.py merge      fold another ledger.csv into this one (--file other.csv)
"""
import argparse
import csv
import difflib
import json
import math
import os
import re
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import comeback
import oddspapi
from core import CORE, HERE, LIVE_LEAGUES, ODDS_LEAGUES, PRIORITY, DixonColes, blend, devig, ev, kelly, load_matches, score_90

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = Path(os.environ.get("PAPERBOOK_DIR", HERE))
LEDGER = DATA_DIR / "ledger.csv"
FIELDS = ["track", "event_id", "market", "selection", "league", "kickoff_utc", "home", "away",
          "created_utc", "odds", "book", "model_p", "market_p", "ev", "units", "status", "pnl",
          "close_p", "close_utc", "clv", "alert_id", "score_h", "score_a"]
MIN_EV = {"model": 0.03, "line": 0.02}
MAX_GAP = 0.12          # model and market further apart than this: flag, do not log
MIN_ODDS = 1.45         # skip heavy chalk with razor-thin breakeven margins
MAX_ODDS = 4.50         # cap longshot noise (9.00-19.00 underdogs distort EV & daily cap)
MODEL_BLEND_W = 0.40    # max weight on raw model prob before computing model-track EV
BOOK_GAP = 0.08         # Dafabet and Pinnacle further apart: 2 in 10,000 past prices, so one may be out of date
MIN_MODEL_W = 0.01      # below this the "model" track is only the market again, so it is not logged
DAILY_CAP_UNITS = 10    # per bet type; flat 1 unit per signal
SETTLE_WAIT_HOURS = 2   # wait 2h after kickoff before querying live score APIs
DEFAULT_BANKROLL = float(os.environ.get("BANKROLL") or 3400.0)
DEFAULT_KELLY_FRAC = 0.25
MAX_STAKE_FRAC = 0.05   # hard cap at 5% of bankroll per bet
SETTLED = ("won", "half won", "push", "half lost", "lost")
NOT_BETTABLE = ("pinnacle", "betfair_ex", "matchbook", "smarkets")
TARGET_EV = 0.03        # printed minimum price
NEAR_PRICE = 1.05       # advice: a price up to 5% short of the lowest one worth taking may still move there
ODDS_URL = "https://api.the-odds-api.com/v4/sports"
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"

# ---------------------------------------------------------------- helpers
def now():
    return datetime.now(timezone.utc)

def iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))

def norm(name):
    s = name.translate(str.maketrans({"ı": "i", "ø": "o", "ß": "ss"}))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|afc|sc|cf)\b", " ", s)
    return re.sub(r"[^a-z0-9]", "", s)

def _load_aliases():
    p = HERE / "teams.json"
    if not p.exists():
        return {}
    return {norm(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()}

def team_mapper(known):
    """Exact or explicit alias only. Never fuzzy-accepts a name."""
    aliases = _load_aliases()
    exact = {norm(t): t for t in known}
    def f(name):
        k = norm(name)
        if k in exact:
            return exact[k]
        v = aliases.get(k)
        return v if v in known else None
    return f

def read_ledger():
    if not LEDGER.exists():
        return []
    with LEDGER.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def write_ledger(rows):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LEDGER)

def read_board_alerts_settled():
    """Find board_alerts_settled.csv in DATA_DIR first, then HERE (for Colab)."""
    for base in (DATA_DIR, HERE):
        f = base / "board_alerts_settled.csv"
        if f.exists() and f.stat().st_size > 0:
            with f.open(newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    return []

SLATE_FIELDS = [
    "kickoff_utc", "league", "home", "away", "xg_h", "xg_a",
    "p_h", "p_d", "p_a", "p_1x", "p_x2", "p_o25", "p_btts",
    "odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25",
    "lean", "lean_p", "lean_odds", "flags", "model_h", "model_d", "model_a", "more",
    "event_id", "f_h", "f_d", "f_a",        # f_*: the forecast, filled in by picks.py
]

def read_slate():
    f = DATA_DIR / "slate.csv"
    if not f.exists():
        return []
    with f.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

def write_slate(rows):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    f = DATA_DIR / "slate.csv"
    tmp = f.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, SLATE_FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(f)

def _build_slate_row(lg, ko, home, away, p, markets, weights, more=None):
    m1 = markets.get("1x2")
    mo = markets.get("ou25")
    flags = []
    if p is None:
        flags.append("mkt-only")
    p_h = p_d = p_a = p_1x = p_x2 = p_o25 = p_btts = ""
    oh = od = oa = oo = ou = ""
    for m, name in ((m1, "1X2"), (mo, "O2.5")):      # without Pinnacle there is no value check
        if not m or m["ref"] is None:
            flags.append(f"no Pinnacle {name}")
    lean, lean_p, lean_odds = "", 0.0, ""
    if m1:
        base = m1["ref"] if m1["ref"] is not None else m1["cons"]
        if p:
            mp = np.array([p[s] for s in m1["sel"]])
            mp = mp / mp.sum()
            if float(np.abs(mp - base).max()) > MAX_GAP:
                flags.append("CHECK NEWS")
            prob = blend(mp, base, weights.get("1x2", 0.35))
        else:
            prob = base
        p_h, p_d, p_a = (round(float(v), 4) for v in prob)
        p_1x, p_x2 = round(p_h + p_d, 4), round(p_a + p_d, 4)
        oh, od, oa = (round(v, 2) if v else "" for v in m1["best"])
    if mo:
        base_o = mo["ref"] if mo["ref"] is not None else mo["cons"]
        if p:
            mp_o = np.array([p[s] for s in mo["sel"]])
            mp_o = mp_o / mp_o.sum()
            prob_o = blend(mp_o, base_o, weights.get("ou", 0.35))
        else:
            prob_o = base_o
        p_o25 = round(float(prob_o[0]), 4)
        oo, ou = (round(v, 2) if v else "" for v in mo["best"])
    elif p:
        p_o25 = round(float(p["O"]), 4)
    if p:
        p_btts = round(float(p["BTTS"]), 4)

    # Pick strongest win-probability lean (zero EV filtering)
    if p_h != "" and p_a != "":
        if p_h >= 0.52 and p_h >= p_a:
            lean, lean_p, lean_odds = f"{home} H", p_h, oh
        elif p_a >= 0.52:
            lean, lean_p, lean_odds = f"{away} A", p_a, oa
        elif p_1x >= 0.72 and p_1x >= p_x2:
            lean, lean_p, lean_odds = f"{home} 1X", p_1x, ""
        elif p_x2 >= 0.72:
            lean, lean_p, lean_odds = f"{away} X2", p_x2, ""
        elif p_o25 != "" and p_o25 >= 0.58:
            lean, lean_p, lean_odds = "Over 2.5", p_o25, oo
        elif p_o25 != "" and (1 - p_o25) >= 0.58:
            lean, lean_p, lean_odds = "Under 2.5", round(1 - p_o25, 4), ou
        else:
            fav = home if p_h >= p_a else away
            lean, lean_p, lean_odds = f"Tight ({fav[:10]})", max(p_h, p_a), (oh if p_h >= p_a else oa)
    return {
        "kickoff_utc": ko.isoformat(), "league": lg, "home": home, "away": away,
        "xg_h": round(float(p["xg_h"]), 2) if p else "",
        "xg_a": round(float(p["xg_a"]), 2) if p else "",
        "p_h": p_h, "p_d": p_d, "p_a": p_a, "p_1x": p_1x, "p_x2": p_x2,
        "p_o25": p_o25, "p_btts": p_btts,
        "odds_h": oh, "odds_d": od, "odds_a": oa, "odds_o25": oo, "odds_u25": ou,
        "lean": lean, "lean_p": round(float(lean_p), 4) if lean_p else "",
        "lean_odds": lean_odds, "flags": " | ".join(flags),
        "model_h": round(float(p["H"]), 4) if p else "", "model_d": round(float(p["D"]), 4) if p else "",
        "model_a": round(float(p["A"]), 4) if p else "",
        "more": json.dumps(more, separators=(",", ":")) if more else "",
    }

def api_key():
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise SystemExit("Set the ODDS_API_KEY environment variable first (see README).")
    return key

_ODDS_LOCK = threading.Lock()
_LAST_ODDS_CALL = 0.0
ODDS_MIN_INTERVAL = 1.1  # spacing between Odds API calls to avoid 429 EXCEEDED_FREQ_LIMIT
OUT_OF_CREDITS = False   # set on the first OUT_OF_USAGE_CREDITS reply; later paid calls are skipped

def odds_get(path, **params):
    """GET from The Odds API with rate-limiting and 429 backoff. Never prints the key."""
    global _LAST_ODDS_CALL, OUT_OF_CREDITS
    if OUT_OF_CREDITS and not path.endswith("/events"):   # the events list is free
        return None
    for attempt in range(4):
        with _ODDS_LOCK:
            wait = ODDS_MIN_INTERVAL - (time.monotonic() - _LAST_ODDS_CALL)
            if wait > 0:
                time.sleep(wait)
            try:
                r = requests.get(f"{ODDS_URL}/{path}", params={"apiKey": api_key(), **params}, timeout=20)
            except requests.RequestException as err:
                _LAST_ODDS_CALL = time.monotonic()
                print(f"[!] Odds API unreachable for {path}: {type(err).__name__}")
                return None
            _LAST_ODDS_CALL = time.monotonic()
            if r.status_code == 429 and attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
        if r.status_code != 200:
            print(f"[!] Odds API error {r.status_code} for {path}: {r.text[:150]}")
            if "OUT_OF_USAGE_CREDITS" in r.text:
                OUT_OF_CREDITS = True
                print("[!] No Odds API credits left: skipping the remaining paid calls in this run.")
            return None
        cost = r.headers.get("x-requests-last")
        if cost and cost != "0":
            print(f"    {path}: cost {cost}, quota left {r.headers.get('x-requests-remaining')}")
        return r.json()
    return None

def fetch_odds(sport):
    return odds_get(f"{sport}/odds", regions="eu", markets="h2h,totals", oddsFormat="decimal") or []

def espn_events(slug, start, end):
    """Scoreboard events for every month touched. ESPN answers 400 to date ranges, so ask by month."""
    months = pd.period_range(f"{start:%Y-%m}", f"{end:%Y-%m}", freq="M")
    events = []
    for month in months:
        r = requests.get(f"{ESPN_URL}/{slug}/scoreboard", timeout=10,
                         params={"dates": month.strftime("%Y%m"), "limit": 300})
        r.raise_for_status()
        events += r.json()["events"]
    return events

def has_fixture(code, hours, at=None):
    """Free check before spending quota. ESPN first, the free Odds API events list as backup."""
    at = at or now()
    sport, slug = ODDS_LEAGUES[code]
    end = at + timedelta(hours=hours)
    inside = lambda s: at < iso(s) <= end
    try:
        return any(inside(e["date"]) for e in espn_events(slug, at, end))
    except (requests.RequestException, KeyError, ValueError):
        events = odds_get(f"{sport}/events")
        if events is None:
            print(f"[!] {code}: could not check fixtures, fetching odds to be safe")
            return True
        return any(inside(e["commence_time"]) for e in events)

def pick_leagues(args):
    if args.leagues:
        codes = [c.strip().upper() for c in args.leagues.split(",") if c.strip()]
        bad = [c for c in codes if c not in ODDS_LEAGUES]
        if bad:
            raise SystemExit(f"Unknown league codes {bad}. Valid: {', '.join(ODDS_LEAGUES)}")
        return codes
    # OddsPapi charges per 5 leagues, so with its key every league is worth asking for
    return list(ODDS_LEAGUES) if args.extra or oddspapi.enabled() else list(PRIORITY)

def min_odds(fair):
    """Lowest price giving TARGET_EV against no-vig 1X2 probabilities (H, D, A)."""
    h, d, a = (float(v) for v in fair)
    t = 1 + TARGET_EV
    return {"H": t / h, "D": t / d, "A": t / a,
            "Home DNB": 1 + (TARGET_EV + a) / h, "Away DNB": 1 + (TARGET_EV + h) / a,
            "1X": t / (h + d), "X2": t / (a + d)}

def save_ratings(models, path=None):
    path = path or DATA_DIR / "ratings_cache.json"
    cache = load_ratings(path)
    cache.update(models)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache), encoding="utf-8")
    tmp.replace(path)

def load_ratings(path=None):
    path = path or DATA_DIR / "ratings_cache.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

def fit_models(d, codes):
    models, cache = {}, {}
    for lg in [c for c in codes if c in CORE]:
        g = d[d.league == lg]
        try:
            models[lg] = DixonColes().fit(g, pd.Timestamp.today().normalize() + pd.Timedelta(days=1))
        except (ValueError, RuntimeError) as err:
            print(f"[!] {lg}: no model ({err})")
            continue
        through = g.date.max()
        cur = g[g.date > through - pd.Timedelta(days=120)]
        cache[lg] = {**models[lg].to_dict(), "current": sorted(set(cur.home) | set(cur.away)),
                     "data_through": str(through.date())}
    save_ratings(cache)
    return models

def parse_event(ev_):
    """-> {market: {'sel': [...], 'ref': pinnacle no-vig or None, 'cons': median no-vig,
                    'best': [odds], 'book': [names]}}"""
    spec = {"1x2": ("h2h", [(ev_["home_team"], None), ("Draw", None), (ev_["away_team"], None)], ["H", "D", "A"]),
            "ou25": ("totals", [("Over", 2.5), ("Under", 2.5)], ["O", "U"])}
    out = {}
    for market, (key, wanted, sel) in spec.items():
        quotes = {}
        for bm in ev_.get("bookmakers", []):
            m = next((m for m in bm.get("markets", []) if m["key"] == key), None)
            if not m:
                continue
            prices = [next((o["price"] for o in m["outcomes"] if o["name"] == n and o.get("point") == pt), None)
                      for n, pt in wanted]
            if all(prices) and devig(prices) is not None:
                quotes[bm["key"]] = prices
        if not quotes:
            continue
        cons = np.median([devig(p) for p in quotes.values()], axis=0)
        best, book = [0.0] * len(sel), [""] * len(sel)
        for name, prices in quotes.items():
            if name.startswith(NOT_BETTABLE):
                continue
            for i, price in enumerate(prices):
                if price > best[i]:
                    best[i], book[i] = price, name
        out[market] = {"sel": sel, "cons": cons / cons.sum(),
                       "ref": devig(quotes["pinnacle"]) if "pinnacle" in quotes else None,
                       "best": best, "book": book}
    return out

def parse_more(event):
    """Draw No Bet, Double Chance, BTTS and every goal line, for the slate's "more" column.

    -> {"book": best bettable prices, "fair": Pinnacle's margin-free chances (BTTS and goal lines)}"""
    names = {"draw_no_bet": ("dnb", (event["home_team"], event["away_team"])), "btts": ("btts", ("Yes", "No")),
             "double_chance": ("dc", ("1X", "12", "X2"))}
    book, fair = {}, {}
    def take(bm, key, prices, store, line=None):
        if not all(prices):
            return
        if bm["key"] == "pinnacle":
            if key in ("btts", "ou") and (p := devig(prices)) is not None:
                p = [round(float(v), 4) for v in p]
                if line:
                    fair.setdefault("ou", {})[line] = p
                else:
                    fair[key] = p
        elif not bm["key"].startswith(NOT_BETTABLE):
            old = store.get(line or key) or [0] * len(prices)
            store[line or key] = [max(o, p) for o, p in zip(old, prices)]
    for bm in event.get("bookmakers", []):
        for m in bm.get("markets", []):
            if m["key"] in names:
                key, wanted = names[m["key"]]
                price = {o["name"]: o["price"] for o in m["outcomes"]}
                take(bm, key, [price.get(n) for n in wanted], book)
            elif m["key"] == "totals":
                price = {(o["name"], o["point"]): o["price"] for o in m["outcomes"]}
                for line in sorted({pt for _, pt in price}):
                    take(bm, "ou", [price.get((n, line)) for n in ("Over", "Under")], book.setdefault("ou", {}), f"{line:g}")
    if not book.get("ou"):
        book.pop("ou", None)
    return {k: v for k, v in (("book", book), ("fair", fair)) if v}

def model_weight(market, weights):
    return min(float(weights.get("1x2" if market == "1x2" else "ou", MODEL_BLEND_W)), MODEL_BLEND_W)

def shrunk_model_probs(mp, base, market, weights):
    """Shrink raw model probabilities toward market using log-pool blend (capped at MODEL_BLEND_W)."""
    return blend(mp, base, model_weight(market, weights))

# ---------------------------------------------------------------- commands
def signals(args):
    codes = pick_leagues(args)
    if not oddspapi.enabled():
        api_key()
    min_o = getattr(args, "min_odds", MIN_ODDS)
    max_o = getattr(args, "max_odds", MAX_ODDS)
    d, models = None, {}
    if any(c in CORE for c in codes):
        d = load_matches(args.source, args.file, refresh=True)
        print(f"Match data through {d.date.max():%Y-%m-%d} ({len(d)} matches)")
        if (pd.Timestamp.today() - d.date.max()).days > 14:
            print("[!] Newest result is over 14 days old. Ratings are stale (normal only in off-season).")
        models = fit_models(d, codes)     # free: cache all of them for the live radar
    # OddsPapi first when its key is set. The Odds API then covers only what is missing.
    board, ask = oddspapi.board(codes, now(), args.hours) if oddspapi.enabled() else ({}, codes)
    wanted = codes if args.leagues or args.extra else PRIORITY
    ask = [c for c in ask if ODDS_LEAGUES[c][0] and c in wanted and os.environ.get("ODDS_API_KEY")]
    with ThreadPoolExecutor(16) as pool:
        flags = list(pool.map(lambda c: has_fixture(c, args.hours), ask))
    ask = [c for c, f in zip(ask, flags) if f]
    active = [c for c in codes if c in board or c in ask]
    idle = [c for c in codes if c not in active]
    print(f"Fixtures in next {args.hours}h: {', '.join(active) or 'none'}"
          + (f" | skipped, no quota used: {', '.join(idle)}" if idle else ""))
    print(f"Odds API cost: {2 * len(ask)} credits | Odds filter: {min_o:.2f}-{max_o:.2f}")
    weights = json.loads((HERE / "weights.json").read_text())
    ledger = read_ledger()
    # by match, not event id: the two odds sources give the same match different ids
    same_bet = lambda r: (r["track"], r["league"], r["kickoff_utc"][:10], norm(r["home"]), norm(r["away"]), bet_type(r["market"]))
    have = {same_bet(r) for r in ledger}
    used = {}
    for r in ledger:
        day = (r["track"], bet_type(r["market"]), r["kickoff_utc"][:10])
        used[day] = used.get(day, 0) + 1
    candidates, slate_new, unmatched = [], [], set()
    for lg in active:
        model = models.get(lg)
        mapper = team_mapper(set(model.idx)) if model else None
        events = board[lg] if lg in board else fetch_odds(ODDS_LEAGUES[lg][0])
        for e in sorted(events, key=lambda e: e["commence_time"]):
            ko = iso(e["commence_time"])
            if not now() < ko <= now() + timedelta(hours=args.hours):
                continue
            markets = parse_event(e)
            if not markets:
                continue
            home, away, p, loggable = e["home_team"], e["away_team"], None, lg not in CORE
            if model:
                h, a = mapper(home), mapper(away)
                unmatched |= {f"{lg}: {n}" for n, m in ((home, h), (away, a)) if not m}
                if h and a:
                    home, away, loggable = h, a, True
                    if model.ready(h, a):
                        p = model.predict(h, a)
            slate_new.append({**_build_slate_row(lg, ko, home, away, p, markets, weights, parse_more(e)), "event_id": e["id"]})
            if loggable:        # the other bet types and goal lines, by the same rule as the line track
                for o in options(slate_new[-1]):
                    if (o["market"] not in ("1x2", "ou25") and o["tested"] and min_o <= o["price"] <= max_o
                            and o["price"] >= o["low"]):
                        candidates.append({
                            "track": "line", "event_id": e["id"], "market": o["market"], "selection": o["selection"],
                            "league": lg, "kickoff_utc": ko.isoformat(), "home": home, "away": away,
                            "created_utc": now().isoformat(timespec="seconds"), "odds": o["price"],
                            "book": "dafabet" if oddspapi.owns(e["id"]) else "", "model_p": "",
                            "market_p": round(o["p"], 4), "ev": round(o["value"], 4), "units": 1, "status": "open"})
            xg = f" | model xG {p['xg_h']:.2f}-{p['xg_a']:.2f}" if p else " | no model"
            print(f"\n{lg} | {ko.astimezone(IST):%a %d %b %H:%M} IST | {home} v {away}{xg}")
            for name, m in markets.items():
                mp = None
                if p:
                    mp = np.array([p[s] for s in m["sel"]])
                    mp = mp / mp.sum()
                ref, gap = m["ref"], 0.0
                base = ref if ref is not None else m["cons"]
                if ref is None:
                    print(f"  {name:5s} no Pinnacle price: no target, no line signal")
                else:
                    fair = blend(mp, ref, weights["1x2" if name == "1x2" else "ou"]) if p else ref
                    targets = (min_odds(fair) if name == "1x2" else
                               {"Over 2.5": (1 + TARGET_EV) / fair[0], "Under 2.5": (1 + TARGET_EV) / fair[1]})
                    print(f"  {name:5s} Min odds (+3% EV): " + " | ".join(f"{k} {v:.2f}" for k, v in targets.items()))
                if p:
                    gap = float(np.abs(mp - base).max())
                    print("        model odds: " + " ".join(f"{s} {1 / q:.2f}" for s, q in zip(m["sel"], mp))
                          + ("   [!] MAX_GAP: model signal blocked, check team news" if gap > MAX_GAP else ""))
                if not loggable:
                    continue
                p_shrunk = shrunk_model_probs(mp, base, name, weights) if p is not None else None
                for i, s in enumerate(m["sel"]):
                    price = m["best"][i]
                    if not price or not (min_o <= price <= max_o):
                        continue
                    tracks = []
                    if p_shrunk is not None and gap <= MAX_GAP and model_weight(name, weights) >= MIN_MODEL_W:
                        tracks.append(("model", ev(p_shrunk[i], price)))
                    if ref is not None:
                        tracks.append(("line", ev(ref[i], price)))
                    for track, value in tracks:
                        if value >= MIN_EV[track]:
                            candidates.append({
                                "track": track, "event_id": e["id"], "market": name, "selection": s,
                                "league": lg, "kickoff_utc": ko.isoformat(), "home": home, "away": away,
                                "created_utc": now().isoformat(timespec="seconds"), "odds": price,
                                "book": m["book"][i], "model_p": round(float(mp[i]), 4) if p else "",
                                "market_p": round(float(base[i]), 4), "ev": round(float(value), 4),
                                "units": 1, "status": "open"})
    added = []
    for c in sorted(candidates, key=lambda c: -c["ev"]):
        k, day = same_bet(c), (c["track"], bet_type(c["market"]), c["kickoff_utc"][:10])
        if k not in have and used.get(day, 0) < DAILY_CAP_UNITS:
            have.add(k)
            used[day] = used.get(day, 0) + 1
            added.append(c)
    write_ledger(ledger + added)
    keep_after = now() - timedelta(hours=12)
    merged_slate = {(r['league'], r['kickoff_utc'], r['home'], r['away']): r
                    for r in read_slate() if iso(r['kickoff_utc']) > keep_after}
    for sr in slate_new:
        merged_slate[(sr['league'], sr['kickoff_utc'], sr['home'], sr['away'])] = sr
    write_slate(sorted(merged_slate.values(), key=lambda r: r['kickoff_utc']))
    print(f'Saved {len(slate_new)} fixture(s) to full match board (slate.csv).')
    print(f"\n{len(added)} new PAPER signals logged (experimental, no proven edge):")
    for c in added:
        print(f"  [{c['track']}] {c['home']} v {c['away']}: {bet_name(c)} "
              f"@{c['odds']} ({c['book']}) claimed EV {c['ev']:+.1%}")
    if unmatched:
        print("\n[!] Unknown team names (price targets shown, not logged). Add them to teams.json:")
        for u in sorted(unmatched):
            lg, raw = u.split(": ", 1)
            known = sorted(set(d[(d.league == lg) & (d.date > d.date.max() - pd.Timedelta(days=400))].home))
            print(f"    {u}  (closest: {difflib.get_close_matches(raw, known, 3, 0.3)})")

BETS = ("Win", "Draw No Bet", "BTTS", "Double Chance", "Goals")   # Surya's five; Goals is the last choice

def bet_type(market):
    """Ledger market -> bet type. Goal lines are "ou25" for 2.5 and "ou2.75" and so on for the others."""
    return {"1x2": "Win", "dnb": "Draw No Bet", "btts": "BTTS", "dc": "Double Chance"}.get(market, "Goals")

def goal_line(market):
    return 2.5 if market == "ou25" else float(market[2:])

def bet_name(r):
    """Ledger row -> the bet in plain words."""
    home, away, sel, kind = r["home"], r["away"], r["selection"], bet_type(r["market"])
    if kind == "Goals":
        return f"{'Over' if sel == 'O' else 'Under'} {goal_line(r['market']):g} goals"
    if kind == "Draw No Bet":
        return f"{home if sel == 'H' else away} Draw No Bet"
    return {"H": f"{home} to win", "D": "Draw", "A": f"{away} to win", "1X": f"{home} or draw", "X2": f"{away} or draw",
            "12": f"{home} or {away}", "Y": "BTTS Yes", "N": "BTTS No"}[sel]

def gap(r, o):
    """How far Dafabet's own chance for this bet is from the fair one, margins removed. 0 when Dafabet lacks a side."""
    book, kind, sel = json.loads(r.get("more") or "{}").get("book", {}), o["bet"], o["selection"]
    if kind in ("Win", "Double Chance"):
        prices, keys = [float(r.get(k) or 0) for k in ("odds_h", "odds_d", "odds_a")], ("H", "D", "A")
        wanted, sharp = {"1X": "HD", "12": "HA", "X2": "DA"}.get(sel, sel), dict(zip(keys, [float(r["p_h"]), float(r["p_d"]), float(r["p_a"])]))
        sharp = sum(sharp.get(k, 0) for k in wanted)
    else:
        line = f"{goal_line(o['market']):g}" if kind == "Goals" else ""
        prices = {"Draw No Bet": book.get("dnb"), "BTTS": book.get("btts"), "Goals": next(
            (v for k, v in book.get("ou", {}).items() if float(k) == float(line)), None) if line else None}[kind]
        if not prices and line == "2.5":
            prices = [float(r.get(k) or 0) for k in ("odds_o25", "odds_u25")]
        keys, wanted, sharp = {"Draw No Bet": "HA", "BTTS": "YN", "Goals": "OU"}[kind], sel, o["p"]
    if not prices or min(prices) <= 1:
        return 0.0
    own = dict(zip(keys, devig(prices)))
    return abs(sharp - sum(own[k] for k in wanted))

def options(r):
    """One slate row -> [dict] for the five bet types: bet, market and selection (as in the ledger), name,
    fair chance p (refunds left out), price, refund (share of the stake expected back),
    low (lowest price worth taking), value (EV at the saved price) and tested (False for the BTTS estimate, which never makes a BET)."""
    flags = r.get("flags") or ""
    num = lambda k: float(r[k]) if r.get(k) else 0.0
    more = json.loads(r.get("more") or "{}")
    book, fair = more.get("book", {}), more.get("fair", {})
    out = []
    def add(market, selection, p, price, refund=0.0, tested=True):
        if 0 < p < 1:
            low = math.ceil((1 + MIN_EV["line"] / (1 - refund)) / p * 100 - 1e-9) / 100
            o = {"market": market, "selection": selection}
            out.append({**o, "bet": bet_type(market), "name": bet_name({**r, **o}), "p": p, "price": price or 0.0,
                        "low": low, "tested": tested,
                        "value": (1 - refund) * ev(p, price) if price else None})
    has_1x2 = "no Pinnacle 1X2" not in flags and num("p_h") and num("p_a")
    has_ou = "no Pinnacle O2.5" not in flags and num("p_o25")
    goals = None
    if has_1x2:
        h, d, a = num("p_h"), num("p_d"), num("p_a")
        add("1x2", "H", h, num("odds_h"))
        add("1x2", "D", d, num("odds_d"))
        add("1x2", "A", a, num("odds_a"))
        dnb, dc = book.get("dnb") or (0, 0), book.get("dc") or (0, 0, 0)
        add("dnb", "H", h / (h + a), dnb[0], d)
        add("dnb", "A", a / (h + a), dnb[1], d)
        add("dc", "1X", h + d, dc[0])
        add("dc", "12", h + a, dc[1])
        add("dc", "X2", a + d, dc[2])
        goals = comeback.rates(max(h, a), min(h, a), num("p_o25") if has_ou else None)
    btts = book.get("btts") or (0, 0)
    if fair.get("btts"):
        yes = fair["btts"][0]
    elif goals and has_ou:      # from Pinnacle's result and goals prices; the raw figure ran 2.7 points low on 8,000 matches
        x = math.prod(1 - math.exp(-g) for g in goals)
        yes = 1 / (1 + math.exp(-math.log(x / (1 - x)) - 0.11))
    else:
        yes = 0
    add("btts", "Y", yes, btts[0], tested=bool(fair.get("btts")))
    add("btts", "N", 1 - yes if yes else 0, btts[1], tested=bool(fair.get("btts")))
    lines = {"2.5": (num("p_o25"), 1 - num("p_o25"))} if has_ou else {}
    lines |= fair.get("ou", {})
    prices = book.get("ou", {})
    if num("odds_o25") and num("odds_u25"):
        prices = {"2.5": (num("odds_o25"), num("odds_u25")), **prices}
    offered = [x for x in lines if x in prices] or [x for x in lines if x == "2.5"] or list(lines)
    for x in offered:
        refund = _refund(float(x), sum(goals)) if goals else 0.0
        over, under = prices.get(x) or (0, 0)
        market = "ou25" if x == "2.5" else f"ou{x}"
        add(market, "O", lines[x][0], over, refund)
        add(market, "U", lines[x][1], under, refund)
    for o in out:
        o["gap"] = float(gap(r, o)) if o["price"] else 0.0
    return out

def _refund(line, goals):
    """Share of the stake returned on average at this goal line: all on a whole-number hit, half on a quarter line."""
    at = lambda n: math.exp(-goals) * goals ** n / math.factorial(n)
    if line % 1 == 0:
        return at(int(line))
    return 0.0 if line % 1 == 0.5 else at(round(line)) / 2

def _offer(o):
    return f"{o['name']} at {o['low']:.2f} or higher"

def _saved(o):
    return f"saved price {o['price']:.2f}" if o["price"] else "no bookmaker price saved"

def advice(r):
    """One slate row -> (verdict, plain words). BET needs the value rule signals() logs "line" picks by:
    EV of at least MIN_EV["line"] against Pinnacle's fair price, at odds from MIN_ODDS to MAX_ODDS."""
    every = options(r)
    tested = [o for o in every if o["tested"]]
    if not tested:
        return "SKIP", "no Pinnacle price saved, so the value can't be checked."
    news = " Check team news first: our model disagrees with the market." if "CHECK NEWS" in (r.get("flags") or "") else ""
    in_range = lambda x: MIN_ODDS <= x <= MAX_ODDS
    odd = [o for o in tested if o["gap"] > BOOK_GAP and o["price"] >= o["low"]]
    tested = [o for o in tested if o["gap"] <= BOOK_GAP]
    if odd and not any(o["price"] >= o["low"] and in_range(o["price"]) for o in tested):
        return "SKIP", (f"{odd[0]['name']} looks good at {odd[0]['price']:.2f}, but Dafabet and Pinnacle disagree by {100 * odd[0]['gap']:.0f} points. "
                        "One price may be out of date, so check the news first.")
    value = [o for o in tested if in_range(o["price"]) and o["price"] >= o["low"]]
    tested = [o for o in tested if o["name"] != "Draw"]      # not one of the five: only a clear BET is worth a mention
    near = [o for o in tested if o["price"] and in_range(o["low"]) and o["low"] <= o["price"] * NEAR_PRICE]
    unpriced = [o for o in tested if not o["price"] and in_range(o["low"]) and o["bet"] in ("Win", "Goals")]
    first = lambda found: [o for o in found if o["bet"] != "Goals"] or found      # goals only when nothing else is there
    if value:
        o = max(first(value), key=lambda o: o["value"])
        also = max((x for x in value if x["bet"] != o["bet"]), key=lambda x: x["value"], default=None)
        news = (f" Also passes: {also['name']}, saved price {also['price']:.2f}, lowest {also['low']:.2f}." if also else "") + news
        return "BET", (f"{o['name']}. Saved price {o['price']:.2f}, lowest worth taking {o['low']:.2f}. "
                       f"Fair chance {o['p']:.0%}, so this price pays a little more than it should.{news}")
    if near:
        o = max(first(near), key=lambda o: o["price"] / o["low"])
        return "WAIT FOR PRICE", f"only take {_offer(o)} ({_saved(o)}, chance {o['p']:.0%}).{news}"
    if unpriced and not any(o["price"] for o in tested if o["bet"] == "Win"):
        o = max(first(unpriced), key=lambda o: o["p"])
        return "WAIT FOR PRICE", f"only take {_offer(o)} ({_saved(o)}, chance {o['p']:.0%}).{news}"
    priced = [o for o in tested if o["price"]]
    if not priced:
        return "SKIP", f"nothing has a fair price between {MIN_ODDS:.2f} and {MAX_ODDS:.2f}.{news}"
    o = max(first(priced), key=lambda o: o["price"] / o["low"])
    return "SKIP", f"every saved price is too low or outside {MIN_ODDS:.2f} to {MAX_ODDS:.2f}. Closest: {o['name']} at {o['price']:.2f}, needs {o['low']:.2f}.{news}"

def all_five(r):
    """Each bet type in brief, likeliest side: lowest price worth taking, then the saved price."""
    out, every = [], options(r)
    for bet in BETS:
        side = [o for o in every if o["bet"] == bet and o["name"] != "Draw" and o["selection"] != "12"]
        if not side:
            out.append(f"{bet}: no fair price")
            continue
        if bet == "Goals" and any(o["price"] for o in side):    # many lines: the one nearest its lowest price
            o = max(side, key=lambda o: o["price"] / o["low"])
        else:
            o = max(side, key=lambda o: o["p"])
        now_at = f"now {o['price']:.2f}" if o["price"] else "no price saved"
        out.append(f"{o['name']} {o['low']:.2f} ({now_at}{'' if o['tested'] else ', our estimate'})")
    return " | ".join(out)

def print_advice(slate):
    order = {"BET": 0, "WAIT FOR PRICE": 1, "SKIP": 2}
    lines = sorted(((*advice(r), r) for r in slate), key=lambda x: (order[x[0]], x[2]["kickoff_utc"]))
    count = lambda v: sum(x[0] == v for x in lines)
    print(f"\n=== WHAT TO DO ({count('BET')} BET | {count('WAIT FOR PRICE')} WAIT FOR PRICE | {count('SKIP')} SKIP) ===")
    print("Check the price on Dafabet before you bet. If it is below the lowest price shown, don't take it.")
    print("'Lowest prices' covers Win, Draw No Bet, BTTS, Double Chance and Goals: the price to wait for, then the saved one.")
    if not count("BET"):
        print("No match is a bet at the saved prices. No bet is a normal result.")
    for verdict, text, r in lines:
        print(f"\n{verdict}: {r['home']} v {r['away']} ({r['league']}, {iso(r['kickoff_utc']).astimezone(IST):%d %b %H:%M} IST)\n   {text}\n   Lowest prices: {all_five(r)}")
    print("\nBET means the price is good compared with Pinnacle, not that it will win. This is still on paper trial.")

def print_comebacks(slate):
    plans = [(r, p) for r in slate if (p := comeback.plan(r))]
    if not plans:
        return
    print("\n=== IF A STRONG FAVOURITE GOES ONE GOAL BEHIND ===")
    print("Lowest live price worth taking: win or draw / win, by the minute it is behind. Below that, leave it.")
    for r, p in plans:
        note = "" if r["league"] in LIVE_LEAGUES else "  [no live alert for this competition, follow the score yourself]"
        print(f"{iso(r['kickoff_utc']).astimezone(IST):%d %b %H:%M} {r['league']} {p}{note}")

def today(args):
    """Print the full unfiltered upcoming match board (sorted by Win %) plus any paper picks."""
    cur = now()
    slate = [r for r in read_slate() if iso(r["kickoff_utc"]) > cur]
    if slate:
        print_advice(slate)
        print_comebacks(slate)
        slate.sort(key=lambda r: -float(r["lean_p"] or 0))
        print(f"\n=== FULL MATCH BOARD ({len(slate)} Upcoming Fixtures — Sorted by Win %, No EV Filter) ===")
        shdr = f"{'KO (IST)':<13} {'LG':<4} {'MATCH':<28} {'xG':<9} {'H/D/A %':<11} {'O2.5':>5} {'BTTS':>5} {'MKT H/D/A':<17} {'TOP LEAN & NOTES'}"
        weights = json.loads((HERE / "weights.json").read_text())
        print(f"H/D/A %, O2.5 and TOP LEAN: market prices without margin, model weight "
              f"{model_weight('1x2', weights):.0%} (1X2) / {model_weight('ou25', weights):.0%} (O2.5)."
              " xG, BTTS and 'model': our model only, which trails the market in backtests.")
        print(shdr)
        print("-" * len(shdr))
        for r in slate:
            ko_ist = iso(r["kickoff_utc"]).astimezone(IST).strftime("%d %b %H:%M")
            match = f"{r['home']} v {r['away']}"[:28]
            xg = f"{float(r['xg_h']):.2f}-{float(r['xg_a']):.2f}" if r.get("xg_h") else "—"
            hda = (f"{round(float(r['p_h'])*100):2d}/{round(float(r['p_d'])*100):2d}/{round(float(r['p_a'])*100):2d}"
                   if r.get("p_h") else "—")
            o25 = f"{round(float(r['p_o25'])*100)}%" if r.get("p_o25") else "—"
            btts = f"{round(float(r['p_btts'])*100)}%" if r.get("p_btts") else "—"
            mkt = f"{r['odds_h'] or '-'}/{r['odds_d'] or '-'}/{r['odds_a'] or '-'}"
            lp = f" ({round(float(r['lean_p'])*100)}%)" if r.get("lean_p") else ""
            lo = f" @{r['lean_odds']}" if r.get("lean_odds") else ""
            fl = f"  [{r['flags']}]" if r.get("flags") else ""
            raw = (" | model " + "/".join(f"{float(r[k]) * 100:.0f}" for k in ("model_h", "model_d", "model_a"))
                   if r.get("model_h") else "")
            print(f"{ko_ist:<13} {r['league']:<4} {match:<28} {xg:<9} {hda:<11} {o25:>5} {btts:>5} {mkt:<17} {r['lean']}{lp}{lo}{fl}{raw}")
    if getattr(args, "clean", False):
        if not slate:
            print("No upcoming fixtures on the board.")
        return
    rows = read_ledger()
    bankroll = float(getattr(args, "bankroll", DEFAULT_BANKROLL))
    k_frac = float(getattr(args, "kelly_frac", DEFAULT_KELLY_FRAC))
    open_rows = [r for r in rows if r["status"] == "open" and r["track"] in ("model", "line")]
    upcoming = sorted([r for r in open_rows if iso(r["kickoff_utc"]) > cur], key=lambda r: r["kickoff_utc"])
    past_open = len(open_rows) - len(upcoming)
    if not upcoming:
        print("\nNo paper picks are open for upcoming matches.")
        if past_open:
            print(f"({past_open} past-kickoff open row(s) awaiting settlement — run `python paper.py settle`.)")
        return
    print(f"\n=== UPCOMING CARD (Bankroll: ₹{bankroll:,.0f} | {k_frac:.2f}x Kelly, cap {MAX_STAKE_FRAC:.0%}) ===")
    hdr = f"{'KO (IST)':<15} {'LG':<4} {'TRK':<5} {'MATCH':<32} {'PICK':<26} {'ODDS':>6} {'MIN':>6} {'EV':>7} {'STAKE':>7}"
    print(hdr)
    print("-" * len(hdr))
    match_of = lambda r: (r["league"], r["kickoff_utc"][:10], norm(r["home"]), norm(r["away"]))
    staked = {}     # one stake per match, preferred types first: several bets on one match win and lose together
    for r in upcoming:
        rank = lambda r: (bet_type(r["market"]) != "Goals", float(r["ev"] or 0))
        if match_of(r) not in staked or rank(r) > rank(staked[match_of(r)]):
            staked[match_of(r)] = r
    for r in upcoming:
        ko_ist = iso(r["kickoff_utc"]).astimezone(IST).strftime("%d %b %H:%M")
        odds_val = float(r["odds"])
        ev_val = float(r["ev"]) if r.get("ev") else 0.0
        p_est, refund = (1.0 + ev_val) / odds_val if odds_val > 0 else 0.0, 0.0
        if r["market"] not in ("1x2", "ou25", "dc", "btts"):      # part of the stake can come back
            p_est = float(r["market_p"])
            refund = min(max(1 - ev_val / (p_est * odds_val - 1), 0.0), 0.9)
        min_o = (1.0 + MIN_EV.get(r["track"], TARGET_EV) / (1 - refund)) / p_est if p_est > 0 else float("inf")
        frac = min(kelly(p_est * (1 - refund), odds_val, refund) * k_frac, MAX_STAKE_FRAC)
        raw_stake = frac * bankroll
        stake = int(round(raw_stake / 10.0) * 10) if bankroll >= 500 else round(raw_stake, 2)
        if raw_stake > 0 and stake == 0 and bankroll >= 500:
            stake = 10
        match = f"{r['home']} v {r['away']}"[:32]
        pick = bet_name(r)[:26]
        print(f"{ko_ist:<15} {r['league']:<4} {r['track']:<5} {match:<32} {pick:<26} "
              f"{odds_val:>6.2f} {min_o:>6.2f} {ev_val:>+6.1%} {'₹'+str(stake) if staked[match_of(r)] is r else 'record':>7}")
    if len(staked) < len(upcoming):
        print("'record' = tracked on paper only, because the match already has a stake above or below.")
    if past_open:
        print(f"\n({past_open} past-kickoff open row(s) awaiting settlement.)")

def close(args):
    rows = read_ledger()
    due = [r for r in rows if r["status"] == "open" and r["track"] != "live"
           and now() < iso(r["kickoff_utc"]) <= now() + timedelta(minutes=args.minutes)]
    if not due:
        return print(f"No open signals kicking off in the next {args.minutes} minutes.")
    for lg in {r["league"] for r in due}:
        lg_rows = [r for r in due if r["league"] == lg]
        found = []
        if oddspapi.enabled() and any(oddspapi.owns(r["event_id"]) for r in lg_rows):
            found += oddspapi.board([lg], now(), args.minutes / 60)[0].get(lg, [])
        if ODDS_LEAGUES[lg][0] and not all(oddspapi.owns(r["event_id"]) for r in lg_rows):
            found += fetch_odds(ODDS_LEAGUES[lg][0])
        events = {e["id"]: e for e in found}
        for r in [r for r in due if r["league"] == lg]:
            e = events.get(r["event_id"])
            if not e or iso(e["commence_time"]) <= now():
                continue
            m = parse_event(e).get(r["market"])
            if not m:
                continue
            p = float((m["ref"] if m["ref"] is not None else m["cons"])[m["sel"].index(r["selection"])])
            r["close_p"], r["close_utc"] = round(p, 4), now().isoformat(timespec="seconds")
            r["clv"] = round(float(r["odds"]) * p - 1, 4)
            print(f"  {r['home']} v {r['away']} {r['selection']}: CLV {r['clv']:+.1%}")
    write_ledger(rows)

def _backfill_clv(r, g):
    if r.get("clv"):
        return
    # Pinnacle closing first; the 2026-27 files dropped it, so fall back to the market average.
    kind = bet_type(r["market"])
    if kind == "BTTS" or (kind == "Goals" and r["market"] != "ou25"):
        return      # no closing odds for these in the files
    keys, sels = (("co", "cu"), "OU") if kind == "Goals" else (("ch", "cd", "ca"), "HDA")
    for prefix, source in (("", "football-data closing"), ("a", "football-data avg closing")):
        cols = [getattr(g, prefix + k, None) for k in keys]
        p = devig(cols) if all(pd.notna(c) for c in cols) else None
        if p is not None:
            chance = dict(zip(sels, map(float, p)))
            refund = chance["D"] if kind == "Draw No Bet" else 0.0
            wins = {"1X": "HD", "12": "HA", "X2": "DA"}.get(r["selection"], r["selection"])
            r["close_p"] = round(sum(chance[s] for s in wins) / (1 - refund), 4)
            r["close_utc"] = source
            r["clv"] = round((1 - refund) * (float(r["odds"]) * r["close_p"] - 1), 4)
            return

def bet_result(market, selection, hg, ag):
    """1 won, 0.5 half won, 0 stake returned, -0.5 half lost, -1 lost."""
    kind = bet_type(market)
    if kind == "Goals":
        line, sign = goal_line(market), 1 if selection == "O" else -1
        halves = [line] if line * 2 == int(line * 2) else [line - 0.25, line + 0.25]
        return sum(sign * ((hg + ag > x) - (hg + ag < x)) for x in halves) / len(halves)
    if kind == "Draw No Bet" and hg == ag:
        return 0
    result = "H" if hg > ag else "A" if hg < ag else "D"
    wins = {"1X": "HD", "12": "HA", "X2": "DA"}.get(selection, selection)
    if kind == "BTTS":
        result = "Y" if hg and ag else "N"
    return 1 if result in wins else -1

def settle_row(r, g):
    """Settle one ledger row from a results row g (mutates r)."""
    hg, ag = int(g.hg), int(g.ag)
    score = bet_result(r["market"], r["selection"], hg, ag)
    r["status"] = {1: "won", 0.5: "half won", 0: "push", -0.5: "half lost", -1: "lost"}[score]
    r["pnl"] = round((score * (float(r["odds"]) - 1) if score > 0 else score) * float(r["units"]), 3)
    r["score_h"], r["score_a"] = hg, ag
    _backfill_clv(r, g)

def settle_live(r, final_h, final_a):
    """Settle a live paper row from the full-time score. Returns False if it needs a manual result."""
    sh, sa = int(r["score_h"]), int(r["score_a"])
    if r["market"] == "live_over":
        result = "won" if final_h + final_a > float(r["selection"]) else "lost"
    else:
        mine, other = (final_h, final_a) if r["selection"] == "home" else (final_a, final_h)
        if r["market"] == "live_dnb":
            result = "won" if mine > other else "push" if mine == other else "lost"
        else:  # next goal: the final score alone cannot order goals if both sides scored later
            more_me, more_other = ((final_h - sh, final_a - sa) if r["selection"] == "home"
                                   else (final_a - sa, final_h - sh))
            if more_me > 0 and more_other > 0:
                return False
            result = "won" if more_me > 0 else "lost"
    mark(r, result)
    return True

def mark(r, result):
    r["status"] = result
    r["pnl"] = round({"won": float(r["odds"]) - 1, "lost": -1.0, "push": 0.0}[result] * float(r["units"]), 3)

def espn_final(code, event_id):
    """(home, away) after 90 minutes, or None if the match is not finished."""
    try:
        r = requests.get(f"{ESPN_URL}/{ODDS_LEAGUES[code][1]}/summary", params={"event": event_id}, timeout=8)
        return score_90(r.json()["header"]["competitions"][0])
    except (requests.RequestException, KeyError, ValueError, IndexError):
        return None

def _team_keys(names, aliases):
    keys = set()
    for n in names:
        if not n:
            continue
        k = norm(n)
        keys.add(k)
        if k in aliases:
            keys.add(norm(aliases[k]))
    return keys

def espn_scoreboard_scores(code, start_dt, end_dt):
    """Free ESPN fallback: list of (kickoff_dt, home_keys, away_keys, hg, ag) for finished games."""
    slug = ODDS_LEAGUES[code][1]
    aliases = _load_aliases()
    out = []
    if not slug:        # not on ESPN: settled from OddsPapi scores
        return out
    try:
        events = espn_events(slug, start_dt - timedelta(days=1), end_dt + timedelta(days=1))
    except (requests.RequestException, KeyError, ValueError) as err:
        print(f"[!] {code}: ESPN scores unavailable ({type(err).__name__})")
        return out
    for ev_ in events:
        try:
            comp = ev_["competitions"][0]
            status = comp["status"]["type"]["name"]
            if status not in ("STATUS_FULL_TIME", "STATUS_FINAL", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"):
                continue
            sides = {}
            for c in comp["competitors"]:
                t = c.get("team", {})
                names = [t.get("displayName"), t.get("shortDisplayName"), t.get("name")]
                sides[c["homeAway"]] = (_team_keys(names, aliases), int(c["score"]))
            if "home" in sides and "away" in sides:
                score = sides["home"][1], sides["away"][1]
                if status.endswith(("_AET", "_PEN")):     # this feed has no score by period, the summary does
                    score = espn_final(code, ev_["id"])
                    if score is None:
                        continue
                out.append((iso(ev_["date"]), sides["home"][0], sides["away"][0], *score))
        except (KeyError, ValueError, IndexError, TypeError):
            continue
    return out

def settle(args):
    rows, n = read_ledger(), 0
    cur = now()
    due = [r for r in rows if r["status"] == "open" and iso(r["kickoff_utc"]) <= cur]
    source = getattr(args, "source", "auto")
    fpath = getattr(args, "file", None)

    # 1. football-data.co.uk for CORE (also backfills closing CLV on already-settled CORE rows)
    core_due = [r for r in due if r["track"] != "live" and r["league"] in CORE]
    need_clv = [r for r in rows if r["status"] in SETTLED and r["track"] != "live"
                and r["league"] in CORE and not r.get("clv")]
    if core_due or need_clv:
        d = load_matches(source, fpath, refresh=True)
        for r in core_due:
            day = pd.Timestamp(r["kickoff_utc"][:10])
            hit = d[(d.league == r["league"]) & (d.home == r["home"]) & (d.away == r["away"])
                    & ((d.date - day).abs() <= pd.Timedelta(days=1))]
            if len(hit) == 1:
                settle_row(r, next(hit.itertuples()))
                n += 1
        for r in need_clv:
            day = pd.Timestamp(r["kickoff_utc"][:10])
            hit = d[(d.league == r["league"]) & (d.home == r["home"]) & (d.away == r["away"])
                    & ((d.date - day).abs() <= pd.Timedelta(days=1))]
            if len(hit) == 1:
                _backfill_clv(r, next(hit.itertuples()))

    # 2. Free ESPN scoreboard for any still-open CORE + EXTRA rows (>2h post-kickoff)
    cutoff = cur - timedelta(hours=SETTLE_WAIT_HOURS)
    espn_due = [r for r in due if r["status"] == "open" and r["track"] != "live"
                and r["league"] in ODDS_LEAGUES and iso(r["kickoff_utc"]) <= cutoff]
    if espn_due:
        aliases = _load_aliases()
        for lg in sorted({r["league"] for r in espn_due}):
            lg_rows = [r for r in espn_due if r["league"] == lg]
            kos = [iso(r["kickoff_utc"]) for r in lg_rows]
            games = espn_scoreboard_scores(lg, min(kos), max(kos))
            for r in lg_rows:
                ko = iso(r["kickoff_utc"])
                hk, ak = _team_keys([r["home"]], aliases), _team_keys([r["away"]], aliases)
                hits = [(hg, ag) for dt, eh, ea, hg, ag in games
                        if abs((dt - ko).total_seconds()) <= 86400 and (hk & eh) and (ak & ea)]
                if len(hits) == 1:
                    hg, ag = hits[0]
                    settle_row(r, argparse.Namespace(hg=hg, ag=ag,
                                                     ch=None, cd=None, ca=None, co=None, cu=None))
                    n += 1

    # 3. Last resort, paid: scores from whichever odds source priced the bet (strict event_id match)
    recent_floor = cur - timedelta(days=3)
    unscored = [r for r in due if r["status"] == "open" and r["track"] != "live"
                and r["league"] in ODDS_LEAGUES and recent_floor <= iso(r["kickoff_utc"]) <= cutoff]
    if oddspapi.enabled():     # 1 request per match, for bets priced by OddsPapi
        finals = {}
        for r in [r for r in unscored if oddspapi.owns(r["event_id"])]:
            if r["event_id"] not in finals:
                finals[r["event_id"]] = oddspapi.final_score(r["event_id"])
            if finals[r["event_id"]]:
                hg, ag = finals[r["event_id"]]
                settle_row(r, argparse.Namespace(hg=hg, ag=ag, ch=None, cd=None, ca=None, co=None, cu=None))
                n += 1
    odds_due = [r for r in unscored if not oddspapi.owns(r["event_id"]) and ODDS_LEAGUES[r["league"]][0]]
    if odds_due and os.environ.get("ODDS_API_KEY"):
        for lg in sorted({r["league"] for r in odds_due}):
            scores = {e["id"]: e for e in odds_get(f"{ODDS_LEAGUES[lg][0]}/scores", daysFrom=3) or []}
            for r in [r for r in odds_due if r["league"] == lg and r["status"] == "open"]:
                e = scores.get(r["event_id"])
                if not e or not e.get("completed") or not e.get("scores"):
                    continue
                s = {x["name"]: int(x["score"]) for x in e["scores"]}
                if e["home_team"] in s and e["away_team"] in s:
                    settle_row(r, argparse.Namespace(hg=s[e["home_team"]], ag=s[e["away_team"]],
                                                     ch=None, cd=None, ca=None, co=None, cu=None))
                    n += 1

    # 4. Live track rows (manual log-live entries)
    for r in [r for r in due if r["track"] == "live"]:
        final = espn_final(r["league"], r["event_id"])
        if final is None:
            continue
        if settle_live(r, *final):
            n += 1
        else:
            print(f"  Manual result needed: python paper.py log-live --mark {r['alert_id']} --result won|lost"
                  f"  ({r['home']} v {r['away']}, next goal for {r['selection']})")
    write_ledger(rows)
    left = sum(r["status"] == "open" for r in rows)
    print(f"Settled {n}. Still open: {left}")

def merge(args):
    """Fold another ledger into this one. Each bet is kept once; a settled copy beats an open one."""
    if not args.file:
        raise SystemExit("Use: python paper.py merge --file other_ledger.csv")
    with open(args.file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        other = list(reader)
    if not set(FIELDS) <= set(reader.fieldnames or []):
        raise SystemExit(f"{args.file} is not a ledger file")
    key = lambda r: (r["track"], r["event_id"], r["market"], r["selection"])
    rows, added, updated = read_ledger(), 0, 0
    at = {key(r): i for i, r in enumerate(rows)}
    for r in other:
        i = at.get(key(r))
        if i is None:
            at[key(r)] = len(rows)
            rows.append(r)
            added += 1
        elif rows[i]["status"] == "open" and r["status"] != "open":
            rows[i] = r
            updated += 1
    if added or updated:
        write_ledger(rows)
    print(f"Merged {args.file}: {added} added, {updated} updated, {len(rows)} total")

def live_summary(rows):
    t = [r for r in rows if r["track"] == "live"]
    done = [r for r in t if r["status"] in ("won", "lost", "push")]
    wins, losses = (sum(r["status"] == s for r in done) for s in ("won", "lost"))
    stake = sum(float(r["units"]) for r in done)
    return {"logged": len(t), "settled": len(done), "wins": wins, "losses": losses,
            "hit_rate": wins / (wins + losses) if wins + losses else None,
            "roi": sum(float(r["pnl"]) for r in done) / stake if stake else None}

def print_bet_types(rows):
    """Which bet types really win. "model" rows are left out: they repeat the line picks."""
    print("\n=== RESULTS BY BET TYPE (paper picks, 1 unit each) ===")
    print(f"{'BET TYPE':<14} {'WON':>5} {'HALF WON':>9} {'RETURNED':>9} {'HALF LOST':>10} {'LOST':>5} {'OPEN':>5} {'PROFIT':>8} {'PER BET':>8}")
    for kind in BETS:
        t = [r for r in rows if r["track"] == "line" and bet_type(r["market"]) == kind]
        n = {s: sum(r["status"] == s for r in t) for s in (*SETTLED, "open")}
        done = [float(r["pnl"]) for r in t if r["status"] in SETTLED]
        total = f"{sum(done):>+8.2f} {sum(done) / len(done):>+8.1%}" if done else f"{'-':>8} {'-':>8}"
        print(f"{kind:<14} {n['won']:>5} {n['half won']:>9} {n['push']:>9} {n['half lost']:>10} {n['lost']:>5} {n['open']:>5} {total}"
              + ("  too few to judge" if len(done) < 100 else ""))
    print("Go by PROFIT, not by how many won: Double Chance wins often but pays little.")

def report(args):
    rows = read_ledger()
    board = read_board_alerts_settled()
    if not rows and not board:
        return print("Ledger is empty.")
    rng = np.random.default_rng(1)
    def ci(x):
        lo, hi = np.percentile(rng.choice(x, (4000, len(x))).mean(1), [2.5, 97.5])
        return f"{x.mean():+.2%} (95% range {lo:+.2%} to {hi:+.2%})"
    if rows and not getattr(args, "clean", False):
        for track in ("model", "line"):
            t = [r for r in rows if r["track"] == track]
            done = [r for r in t if r["status"] in SETTLED]
            clv = np.array([float(r["clv"]) for r in t if r["clv"] and r["status"] != "open"])
            print(f"\n[{track}] signals {len(t)}, settled {len(done)}, with closing price {len(clv)}")
            if done:
                print("  ROI:", ci(np.array([float(r["pnl"]) / float(r["units"]) for r in done])))
            if len(clv):
                print("  CLV:", ci(clv))
            good = len(clv) >= 300 and np.percentile(rng.choice(clv, (4000, len(clv))).mean(1), 2.5) > 0
            print("  Verdict:", "positive CLV so far, keep testing" if good else
                  "NOT PROVEN (need 300+ closing prices and a CLV range fully above zero)")
        print_bet_types(rows)
        s = live_summary(rows)
        print(f"\n[live] logged {s['logged']}, settled {s['settled']} ({s['wins']}W {s['losses']}L)")
        if s["roi"] is not None:
            hit = f"{s['hit_rate']:.1%}" if s["hit_rate"] is not None else "n/a"
            print(f"  Hit rate {hit} | ROI {s['roi']:+.1%} (self-entered odds)")
            if s["settled"] < 300:
                print("  Too few results to mean anything yet (want 300+).")
    if board:
        stats = defaultdict(lambda: {"WIN": 0, "PUSH": 0, "LOSS": 0, "SCORED": 0})
        tot_w = tot_p = tot_l = 0
        for r in board:
            st = r["signal_key"].split(" -> ")[0].strip()
            out = r["outcome"]
            stats[st][out] += 1
            if r.get("scored_after") == "Y":
                stats[st]["SCORED"] += 1
            tot_w += (out == "WIN")
            tot_p += (out == "PUSH")
            tot_l += (out == "LOSS")
        dec = tot_w + tot_l
        pct = f"{tot_w / dec:.1%}" if dec else "n/a"
        print(f"\n[live-board] settled {len(board)} ({tot_w}W {tot_p}P {tot_l}L | {pct} ex-P)")
        for st, d in sorted(stats.items()):
            d_dec = d["WIN"] + d["LOSS"]
            d_tot = d_dec + d["PUSH"]
            wp = f"{d['WIN'] / d_dec:.1%}" if d_dec else "n/a"
            gp = f"{d['SCORED'] / d_tot:.1%}" if d_tot else "n/a"
            print(f"  {st:<15} {d['WIN']}W {d['PUSH']}P {d['LOSS']}L | Win {wp} | GoalAfter {gp}")

# ---------------------------------------------------------------- cli
def main():
    import radar
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["signals", "today", "close", "settle", "report", "alerts", "log-live", "merge"])
    ap.add_argument("--source", default="auto", choices=["auto", "fd", "github"])
    ap.add_argument("--file", help="local Matches.csv; merge: the other ledger")
    ap.add_argument("--hours", type=int, default=36, help="signals: look-ahead window")
    ap.add_argument("--leagues", help="signals/alerts: comma list, e.g. E0,E1,UCL")
    ap.add_argument("--extra", action="store_true", help="signals: every league, including JPN AUS KSA and the domestic cups")
    ap.add_argument("--min-odds", type=float, default=MIN_ODDS, help="signals: minimum odds to log")
    ap.add_argument("--max-odds", type=float, default=MAX_ODDS, help="signals: maximum odds to log")
    ap.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL, help="today: bankroll in INR")
    ap.add_argument("--kelly-frac", type=float, default=DEFAULT_KELLY_FRAC, help="today: Kelly fraction")
    ap.add_argument("--minutes", type=int, default=45, help="close: kickoff window")
    ap.add_argument("--clean", action="store_true", help="today/report: hide paper-trading ledger")
    ap.add_argument("--id", type=int, help="log-live: alert number")
    ap.add_argument("--odds", type=float, help="log-live: live odds you saw")
    ap.add_argument("--market", choices=["over", "dnb", "next"], help="log-live: market")
    ap.add_argument("--score", help="log-live: score when you took the price, e.g. 0-1")
    ap.add_argument("--mark", type=int, help="log-live: alert number to mark by hand")
    ap.add_argument("--result", choices=["won", "lost", "push"], help="log-live: with --mark")
    a = ap.parse_args()
    {"signals": signals, "today": today, "close": close, "settle": settle, "report": report,
     "alerts": radar.alerts, "log-live": radar.log_live, "merge": merge}[a.command](a)

if __name__ == "__main__":
    main()
