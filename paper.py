"""AI_DAFA v2: paper-trading CLI. No real money is staked anywhere in this project.

  python paper.py signals    fair odds, minimum +3% EV prices, log paper signals
  python paper.py close      snapshot near-closing prices for open signals
  python paper.py settle     fill results and P/L
  python paper.py report     ROI and closing-line value per track
  python paper.py alerts     live pressure radar (information only)
  python paper.py log-live   paper-log a live alert with the odds you saw
"""
import argparse
import csv
import difflib
import json
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core import CORE, EXTRA, HERE, LEAGUES, DixonColes, blend, devig, ev, load_matches

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = Path(os.environ.get("PAPERBOOK_DIR", HERE))
LEDGER = DATA_DIR / "ledger.csv"
FIELDS = ["track", "event_id", "market", "selection", "league", "kickoff_utc", "home", "away",
          "created_utc", "odds", "book", "model_p", "market_p", "ev", "units", "status", "pnl",
          "close_p", "close_utc", "clv", "alert_id", "score_h", "score_a"]
MIN_EV = {"model": 0.03, "line": 0.02}
MAX_GAP = 0.12          # model and market further apart than this: flag, do not log
DAILY_CAP_UNITS = 10    # flat 1 unit per signal
NOT_BETTABLE = ("pinnacle", "betfair_ex", "matchbook", "smarkets")
TARGET_EV = 0.03        # printed minimum price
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

def team_mapper(known):
    """Exact or explicit alias only. Never fuzzy-accepts a name."""
    aliases = {norm(k): v for k, v in json.loads((HERE / "teams.json").read_text(encoding="utf-8")).items()}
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

def api_key():
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise SystemExit("Set the ODDS_API_KEY environment variable first (see README).")
    return key

def odds_get(path, **params):
    """GET from The Odds API. Returns a list, or None on failure. Never prints the key."""
    try:
        r = requests.get(f"{ODDS_URL}/{path}", params={"apiKey": api_key(), **params}, timeout=20)
    except requests.RequestException as err:
        print(f"[!] Odds API unreachable for {path}: {type(err).__name__}")
        return None
    if r.status_code != 200:
        print(f"[!] Odds API error {r.status_code} for {path}: {r.text[:150]}")
        return None
    cost = r.headers.get("x-requests-last")
    if cost and cost != "0":
        print(f"    {path}: cost {cost}, quota left {r.headers.get('x-requests-remaining')}")
    return r.json()

def fetch_odds(sport):
    return odds_get(f"{sport}/odds", regions="eu", markets="h2h,totals", oddsFormat="decimal") or []

def has_fixture(code, hours, at=None):
    """Free check before spending quota. ESPN first, the free Odds API events list as backup."""
    at = at or now()
    sport, slug = LEAGUES[code]
    end = at + timedelta(hours=hours)
    inside = lambda s: at < iso(s) <= end
    try:
        r = requests.get(f"{ESPN_URL}/{slug}/scoreboard", timeout=6, params={
            "dates": f"{at - timedelta(days=1):%Y%m%d}-{end + timedelta(days=1):%Y%m%d}", "limit": 300})
        r.raise_for_status()
        return any(inside(e["date"]) for e in r.json()["events"])
    except (requests.RequestException, KeyError, ValueError):
        events = odds_get(f"{sport}/events")
        if events is None:
            print(f"[!] {code}: could not check fixtures, fetching odds to be safe")
            return True
        return any(inside(e["commence_time"]) for e in events)

def pick_leagues(args):
    if args.leagues:
        codes = [c.strip().upper() for c in args.leagues.split(",") if c.strip()]
        bad = [c for c in codes if c not in LEAGUES]
        if bad:
            raise SystemExit(f"Unknown league codes {bad}. Valid: {', '.join(LEAGUES)}")
        return codes
    return list(CORE) + (list(EXTRA) if args.extra else [])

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

# ---------------------------------------------------------------- commands
def signals(args):
    codes = pick_leagues(args)
    api_key()
    d, models = None, {}
    if any(c in CORE for c in codes):
        d = load_matches(args.source, args.file, refresh=True)
        print(f"Match data through {d.date.max():%Y-%m-%d} ({len(d)} matches)")
        if (pd.Timestamp.today() - d.date.max()).days > 14:
            print("[!] Newest result is over 14 days old. Ratings are stale (normal only in off-season).")
        models = fit_models(d, codes)     # free: cache all of them for the live radar
    with ThreadPoolExecutor(16) as pool:
        flags = list(pool.map(lambda c: has_fixture(c, args.hours), codes))
    active = [c for c, f in zip(codes, flags) if f]
    idle = [c for c, f in zip(codes, flags) if not f]
    print(f"Fixtures in next {args.hours}h: {', '.join(active) or 'none'}"
          + (f" | skipped, no quota used: {', '.join(idle)}" if idle else ""))
    print(f"Estimated cost: {2 * len(active)} credits")
    weights = json.loads((HERE / "weights.json").read_text())
    ledger = read_ledger()
    have = {(r["track"], r["event_id"], r["market"], r["selection"]) for r in ledger}
    used = {}
    for r in ledger:
        day = (r["track"], r["kickoff_utc"][:10])
        used[day] = used.get(day, 0) + 1
    candidates, unmatched = [], set()
    for lg in active:
        model = models.get(lg)
        mapper = team_mapper(set(model.idx)) if model else None
        for e in sorted(fetch_odds(LEAGUES[lg][0]), key=lambda e: e["commence_time"]):
            ko = iso(e["commence_time"])
            if not now() < ko <= now() + timedelta(hours=args.hours):
                continue
            markets = parse_event(e)
            if not markets:
                continue
            home, away, p, loggable = e["home_team"], e["away_team"], None, lg in EXTRA
            if model:
                h, a = mapper(home), mapper(away)
                unmatched |= {f"{lg}: {n}" for n, m in ((home, h), (away, a)) if not m}
                if h and a:
                    home, away, loggable = h, a, True
                    if model.ready(h, a):
                        p = model.predict(h, a)
            xg = f" | model xG {p['xg_h']:.2f}-{p['xg_a']:.2f}" if p else " | no model"
            print(f"\n{lg} | {ko.astimezone(IST):%a %d %b %H:%M} IST | {home} v {away}{xg}")
            for name, m in markets.items():
                mp = None
                if p:
                    mp = np.array([p[s] for s in m["sel"]])
                    mp = mp / mp.sum()
                ref, gap = m["ref"], 0.0
                if ref is None:
                    print(f"  {name:5s} no Pinnacle price: no target, no line signal")
                else:
                    fair = blend(mp, ref, weights["1x2" if name == "1x2" else "ou"]) if p else ref
                    targets = (min_odds(fair) if name == "1x2" else
                               {"Over 2.5": (1 + TARGET_EV) / fair[0], "Under 2.5": (1 + TARGET_EV) / fair[1]})
                    print(f"  {name:5s} Min odds (+3% EV): " + " | ".join(f"{k} {v:.2f}" for k, v in targets.items()))
                if p:
                    base = ref if ref is not None else m["cons"]
                    gap = float(np.abs(mp - base).max())
                    print("        model odds: " + " ".join(f"{s} {1 / q:.2f}" for s, q in zip(m["sel"], mp))
                          + ("   [!] MAX_GAP: model signal blocked, check team news" if gap > MAX_GAP else ""))
                if not loggable:
                    continue
                for i, s in enumerate(m["sel"]):
                    if not m["best"][i]:
                        continue
                    tracks = []
                    if p and gap <= MAX_GAP:
                        tracks.append(("model", ev(mp[i], m["best"][i])))
                    if ref is not None:
                        tracks.append(("line", ev(ref[i], m["best"][i])))
                    base = ref if ref is not None else m["cons"]
                    for track, value in tracks:
                        if value >= MIN_EV[track]:
                            candidates.append({
                                "track": track, "event_id": e["id"], "market": name, "selection": s,
                                "league": lg, "kickoff_utc": ko.isoformat(), "home": home, "away": away,
                                "created_utc": now().isoformat(timespec="seconds"), "odds": m["best"][i],
                                "book": m["book"][i], "model_p": round(float(mp[i]), 4) if p else "",
                                "market_p": round(float(base[i]), 4), "ev": round(float(value), 4),
                                "units": 1, "status": "open"})
    added = []
    for c in sorted(candidates, key=lambda c: -c["ev"]):
        k, day = (c["track"], c["event_id"], c["market"], c["selection"]), (c["track"], c["kickoff_utc"][:10])
        # one signal per match and market per track, and a daily cap
        same = any(x[:3] == k[:3] for x in have)
        if not same and used.get(day, 0) < DAILY_CAP_UNITS:
            have.add(k)
            used[day] = used.get(day, 0) + 1
            added.append(c)
    write_ledger(ledger + added)
    print(f"\n{len(added)} new PAPER signals logged (experimental, no proven edge):")
    for c in added:
        print(f"  [{c['track']}] {c['home']} v {c['away']} {c['market']} {c['selection']} "
              f"@{c['odds']} ({c['book']}) claimed EV {c['ev']:+.1%}")
    if unmatched:
        print("\n[!] Unknown team names (price targets shown, not logged). Add them to teams.json:")
        for u in sorted(unmatched):
            lg, raw = u.split(": ", 1)
            known = sorted(set(d[(d.league == lg) & (d.date > d.date.max() - pd.Timedelta(days=400))].home))
            print(f"    {u}  (closest: {difflib.get_close_matches(raw, known, 3, 0.3)})")

def close(args):
    rows = read_ledger()
    due = [r for r in rows if r["status"] == "open" and r["track"] != "live"
           and now() < iso(r["kickoff_utc"]) <= now() + timedelta(minutes=args.minutes)]
    if not due:
        return print(f"No open signals kicking off in the next {args.minutes} minutes.")
    for lg in {r["league"] for r in due}:
        events = {e["id"]: e for e in fetch_odds(LEAGUES[lg][0])}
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

def settle_row(r, g):
    """Settle one ledger row from a results row g (mutates r)."""
    hg, ag = int(g.hg), int(g.ag)
    won = {"H": hg > ag, "D": hg == ag, "A": hg < ag, "O": hg + ag >= 3, "U": hg + ag < 3}[r["selection"]]
    r["status"] = "won" if won else "lost"
    r["pnl"] = round((float(r["odds"]) - 1 if won else -1) * float(r["units"]), 3)
    if not r.get("clv"):
        cols, sels = ([g.ch, g.cd, g.ca], "HDA") if r["market"] == "1x2" else ([g.co, g.cu], "OU")
        p = devig(cols) if all(pd.notna(c) for c in cols) else None
        if p is not None:
            r["close_p"] = round(float(p[sels.index(r["selection"])]), 4)
            r["close_utc"] = "football-data closing"
            r["clv"] = round(float(r["odds"]) * r["close_p"] - 1, 4)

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
    """(home, away) full-time score, or None if not final or decided after 90 minutes."""
    try:
        r = requests.get(f"{ESPN_URL}/{LEAGUES[code][1]}/summary", params={"event": event_id}, timeout=8)
        comp = r.json()["header"]["competitions"][0]
        if comp["status"]["type"]["name"] not in ("STATUS_FULL_TIME", "STATUS_FINAL"):
            return None
        side = {c["homeAway"]: int(c["score"]) for c in comp["competitors"]}
        return side["home"], side["away"]
    except (requests.RequestException, KeyError, ValueError, IndexError):
        return None

def settle(args):
    rows, n = read_ledger(), 0
    due = [r for r in rows if r["status"] == "open" and iso(r["kickoff_utc"]) <= now()]
    core_due = [r for r in due if r["track"] != "live" and r["league"] in CORE]
    if core_due:
        d = load_matches(args.source, args.file, refresh=True)
        for r in core_due:
            day = pd.Timestamp(r["kickoff_utc"][:10])
            hit = d[(d.league == r["league"]) & (d.home == r["home"]) & (d.away == r["away"])
                    & ((d.date - day).abs() <= pd.Timedelta(days=1))]
            if len(hit) == 1:
                settle_row(r, next(hit.itertuples()))
                n += 1
    extra_due = [r for r in due if r["track"] != "live" and r["league"] in EXTRA]
    for lg in {r["league"] for r in extra_due}:
        scores = {e["id"]: e for e in odds_get(f"{LEAGUES[lg][0]}/scores", daysFrom=3) or []}
        for r in [r for r in extra_due if r["league"] == lg]:
            e = scores.get(r["event_id"])
            if not e or not e.get("completed") or not e.get("scores"):
                continue
            s = {x["name"]: int(x["score"]) for x in e["scores"]}
            settle_row(r, argparse.Namespace(hg=s[e["home_team"]], ag=s[e["away_team"]],
                                             ch=None, cd=None, ca=None, co=None, cu=None))
            n += 1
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

def live_summary(rows):
    t = [r for r in rows if r["track"] == "live"]
    done = [r for r in t if r["status"] in ("won", "lost", "push")]
    wins, losses = (sum(r["status"] == s for r in done) for s in ("won", "lost"))
    stake = sum(float(r["units"]) for r in done)
    return {"logged": len(t), "settled": len(done), "wins": wins, "losses": losses,
            "hit_rate": wins / (wins + losses) if wins + losses else None,
            "roi": sum(float(r["pnl"]) for r in done) / stake if stake else None}

def report(args):
    rows = read_ledger()
    if not rows:
        return print("Ledger is empty.")
    rng = np.random.default_rng(1)
    def ci(x):
        lo, hi = np.percentile(rng.choice(x, (4000, len(x))).mean(1), [2.5, 97.5])
        return f"{x.mean():+.2%} (95% range {lo:+.2%} to {hi:+.2%})"
    for track in ("model", "line"):
        t = [r for r in rows if r["track"] == track]
        done = [r for r in t if r["status"] in ("won", "lost")]
        clv = np.array([float(r["clv"]) for r in t if r["clv"] and r["status"] != "open"])
        print(f"\n[{track}] signals {len(t)}, settled {len(done)}, with closing price {len(clv)}")
        if done:
            print("  ROI:", ci(np.array([float(r["pnl"]) / float(r["units"]) for r in done])))
        if len(clv):
            print("  CLV:", ci(clv))
        good = len(clv) >= 300 and np.percentile(rng.choice(clv, (4000, len(clv))).mean(1), 2.5) > 0
        print("  Verdict:", "positive CLV so far, keep testing" if good else
              "NOT PROVEN (need 300+ closing prices and a CLV range fully above zero)")
    s = live_summary(rows)
    print(f"\n[live] logged {s['logged']}, settled {s['settled']} ({s['wins']}W {s['losses']}L)")
    if s["roi"] is not None:
        hit = f"{s['hit_rate']:.1%}" if s["hit_rate"] is not None else "n/a"
        print(f"  Hit rate {hit} | ROI {s['roi']:+.1%} (self-entered odds)")
        if s["settled"] < 300:
            print("  Too few results to mean anything yet (want 300+).")

# ---------------------------------------------------------------- cli
def main():
    import radar
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["signals", "close", "settle", "report", "alerts", "log-live"])
    ap.add_argument("--source", default="auto", choices=["auto", "fd", "github"])
    ap.add_argument("--file", help="local Matches.csv")
    ap.add_argument("--hours", type=int, default=36, help="signals: look-ahead window")
    ap.add_argument("--leagues", help="signals/alerts: comma list, e.g. E0,E1,UCL")
    ap.add_argument("--extra", action="store_true", help="signals: include the 6 extra leagues")
    ap.add_argument("--minutes", type=int, default=45, help="close: kickoff window")
    ap.add_argument("--id", type=int, help="log-live: alert number")
    ap.add_argument("--odds", type=float, help="log-live: live odds you saw")
    ap.add_argument("--market", choices=["over", "dnb", "next"], help="log-live: market")
    ap.add_argument("--score", help="log-live: score when you took the price, e.g. 0-1")
    ap.add_argument("--mark", type=int, help="log-live: alert number to mark by hand")
    ap.add_argument("--result", choices=["won", "lost", "push"], help="log-live: with --mark")
    a = ap.parse_args()
    {"signals": signals, "close": close, "settle": settle, "report": report,
     "alerts": radar.alerts, "log-live": radar.log_live}[a.command](a)

if __name__ == "__main__":
    main()
