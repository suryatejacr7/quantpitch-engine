"""Live pressure radar. Information only: no stakes, no probabilities, unproven."""
import csv
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import paper
from core import CORE, LEAGUES, ODDS_LEAGUES

WINDOW = (20, 75)
ALERT_FIELDS = ["alert_id", "created_utc", "league", "event_id", "type", "team", "side", "home", "away",
                "minute", "score_h", "score_a", "pressure", "target", "kickoff_utc"]

def alerts_path():
    return paper.DATA_DIR / "live_alerts.csv"

def get_json(url, params=None):
    try:
        r = requests.get(url, params=params, timeout=3.5)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None

# ---------------------------------------------------------------- parsing
def minute_of(status):
    clock = str(status.get("displayClock", "0")).strip().upper()
    if clock == "HT" or status.get("type", {}).get("name") == "STATUS_HALFTIME":
        return 45
    try:
        return int(clock.split("'")[0].split("+")[0])
    except ValueError:
        return 0

def parse_live(code, event, summary):
    """One live match -> dict with 'home'/'away' blocks, joined by team id. None if stats are missing."""
    try:
        comp = event["competitions"][0]
        side = {c["homeAway"]: c for c in comp["competitors"]}
        stats = {str(t["team"]["id"]): {s["name"]: s.get("displayValue") for s in t.get("statistics", [])}
                 for t in summary["boxscore"]["teams"]}
        m = {"league": code, "event_id": str(event["id"]), "kickoff_utc": event["date"],
             "minute": minute_of(event["status"])}
        for key in ("home", "away"):
            c = side[key]
            s = stats[str(c["team"]["id"])]
            num = lambda n: float(str(s.get(n) or 0).replace("%", ""))
            m[key] = {"name": c["team"]["displayName"], "goals": int(c["score"]),
                      "poss": num("possessionPct"), "sot": num("shotsOnTarget"), "shots": num("totalShots"),
                      "corners": num("wonCorners"), "reds": num("redCards")}
        if m["home"]["shots"] + m["away"]["shots"] == 0:
            return None
        return m
    except (KeyError, TypeError, ValueError, IndexError):
        return None

# ---------------------------------------------------------------- ratings
def pregame(m, ratings):
    """Cached strength for both sides: {'home': (rank, rating), 'away': ...} or None."""
    cache = ratings.get(m["league"])
    if not cache:
        return None
    teams, p = cache["teams"], cache["p"]
    n = len(teams)
    strength = {t: p[i] + p[n + i] for i, t in enumerate(teams)}
    table = sorted((t for t in cache.get("current", teams) if t in strength), key=lambda t: -strength[t])
    mapper = paper.team_mapper(set(table))
    names = {k: mapper(m[k]["name"]) for k in ("home", "away")}
    if not all(names.values()):
        return None
    return {k: (table.index(t) + 1, strength[t]) for k, t in names.items()}

# ---------------------------------------------------------------- scoring
def pressure(me, other):
    return 3 * me["sot"] + me["shots"] + 2 * me["corners"] + 10 * max(0, other["reds"] - me["reds"])

def sterile(t):
    return t["poss"] >= 65 and t["sot"] <= 2 and t["corners"] <= 3

def evaluate(m, ratings):
    if not WINDOW[0] <= m["minute"] <= WINDOW[1]:
        return []
    pre, out = pregame(m, ratings), []
    total_sot = m["home"]["sot"] + m["away"]["sot"]
    goals = m["home"]["goals"] + m["away"]["goals"]
    for key, opp in (("home", "away"), ("away", "home")):
        me, other = m[key], m[opp]
        deficit = other["goals"] - me["goals"]
        diff = pressure(me, other) - pressure(other, me)
        if deficit < 0 or deficit > 1:
            continue
        base = {"team": me["name"], "side": key, "pressure": int(diff)}
        if sterile(me):
            out.append({**base, "type": "STERILE_POSSESSION", "target": "SKIP"})
            continue
        dc = "1X" if key == "home" else "X2"
        if deficit == 1:
            mkts = f"{dc} (Double Chance) / DNB / Next Goal" + (" / BTTS" if me["goals"] == 0 else "")
        else:
            mkts = "ML / DNB / Next Goal"
        target = f"{me['name']}: {mkts}"
        sot_gap, cor_gap = me["sot"] - other["sot"], me["corners"] - other["corners"]
        favourite = bool(pre) and pre[key][0] <= 5 and pre[key][1] - pre[opp][1] >= 0.25
        level_or_0_1 = deficit == 0 or (me["goals"] == 0 and other["goals"] == 1)
        dominating = me["sot"] >= 4 and (sot_gap >= 3 or (sot_gap >= 2 and cor_gap >= 3))
        if favourite and level_or_0_1 and dominating:
            kind = "DOMINANT_FAVORITE"
        elif other["reds"] > me["reds"] and diff >= 8:
            kind = "RED_CARD_EDGE"
        elif me["sot"] >= 4 and diff >= 15:
            kind = "TRAILING_PRESSURE" if deficit else "PRESSURE"
        else:
            continue
        note = f"pre-match rank #{pre[key][0]} vs #{pre[opp][0]}" if pre else "no rating"
        out.append({**base, "type": kind, "target": target, "note": note})
    both_sterile = any(a["type"] == "STERILE_POSSESSION" for a in out)
    if total_sot >= 9 and goals <= 2 and not both_sterile:
        btts_tag = " / BTTS" if (m["home"]["goals"] == 0 or m["away"]["goals"] == 0) and m["home"]["sot"] >= 3 and m["away"]["sot"] >= 3 else ""
        out.append({"type": "OPEN_GAME", "team": "", "side": "", "pressure": int(total_sot),
                    "target": f"Over {goals + 0.5} Goals{btts_tag}"})
    base = {k: m[k] for k in ("league", "event_id", "minute", "kickoff_utc")}
    base.update(home=m["home"]["name"], away=m["away"]["name"],
                score_h=m["home"]["goals"], score_a=m["away"]["goals"])
    return [{**base, **a} for a in out]

# ---------------------------------------------------------------- log
def read_alerts():
    if not alerts_path().exists():
        return []
    with alerts_path().open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def log_alerts(found):
    """Append new alerts, one per match + type + team. Sets alert_id on every item."""
    old = read_alerts()
    seen = {(r["event_id"], r["type"], r["team"]): int(r["alert_id"]) for r in old}
    new, nxt = [], max(seen.values(), default=0) + 1
    for a in found:
        key = (str(a["event_id"]), a["type"], a["team"])
        if key not in seen:
            seen[key] = nxt
            new.append({**a, "alert_id": nxt, "created_utc": paper.now().isoformat(timespec="seconds")})
            nxt += 1
        a["alert_id"] = seen[key]
    if new:
        alerts_path().parent.mkdir(parents=True, exist_ok=True)
        fresh = not alerts_path().exists()
        with alerts_path().open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ALERT_FIELDS, restval="", extrasaction="ignore")
            if fresh:
                w.writeheader()
            w.writerows(new)
    return len(new)

# ---------------------------------------------------------------- scan
def scan(codes, get=get_json, workers=24):
    """Fetch scoreboards then live summaries in parallel. -> (matches, live_count, problems)."""
    url = paper.ESPN_URL
    with ThreadPoolExecutor(workers) as pool:
        boards = list(pool.map(lambda c: get(f"{url}/{ODDS_LEAGUES[c][1]}/scoreboard"), codes))
        problems = [f"{c}: scoreboard failed" for c, b in zip(codes, boards) if b is None]
        live = [(c, e) for c, b in zip(codes, boards) if b for e in b.get("events", [])
                if e.get("status", {}).get("type", {}).get("state") == "in"]
        inside = [(c, e) for c, e in live if WINDOW[0] <= minute_of(e["status"]) <= WINDOW[1]]
        sums = list(pool.map(lambda x: get(f"{url}/{ODDS_LEAGUES[x[0]][1]}/summary", {"event": x[1]["id"]}), inside))
    matches = []
    for (c, e), s in zip(inside, sums):
        m = parse_live(c, e, s) if s else None
        if m:
            matches.append(m)
        else:
            problems.append(f"{c}: no live stats for {e.get('name', e.get('id'))}")
    return matches, len(live), problems

def alerts(args):
    start = time.perf_counter()
    codes = paper.pick_leagues(args) if args.leagues else list(LEAGUES)
    ratings = paper.load_ratings()
    if not ratings:
        print("[!] No ratings_cache.json: run `signals` first to enable favourite tags.")
    matches, live, problems = scan(codes)
    found = [a for m in matches for a in evaluate(m, ratings)]
    new = log_alerts(found)
    for p in problems:
        print(f"[!] {p}")
    for m in matches:
        mine = [a for a in found if a["event_id"] == m["event_id"]]
        if not mine:
            continue
        h, a = m["home"], m["away"]
        print(f"\n[{m['league']} {m['minute']}'] {h['name']} {h['goals']}-{a['goals']} {a['name']}")
        print(f"  SoT {h['sot']:.0f}-{a['sot']:.0f} | shots {h['shots']:.0f}-{a['shots']:.0f} | "
              f"corners {h['corners']:.0f}-{a['corners']:.0f} | reds {h['reds']:.0f}-{a['reds']:.0f}")
        for x in mine:
            if x["target"] == "SKIP":
                print(f"  #{x['alert_id']} STERILE POSSESSION ({x['team']}): skip")
            else:
                print(f"  #{x['alert_id']} {x['type'].replace('_', ' ')} -> {x['target']}"
                      + (f"  ({x['note']})" if x.get("note") else ""))
    print(f"\n{live} live, {len(matches)} in {WINDOW[0]}'-{WINDOW[1]}' with stats, {len(found)} alerts "
          f"({new} new) in {time.perf_counter() - start:.1f}s. Unproven: not a betting signal.")

# ---------------------------------------------------------------- paper log
def live_row(alert, odds, market=None, score=None):
    market = market or ("over" if alert["type"] == "OPEN_GAME" else "next")
    sh, sa = (int(v) for v in score.split("-")) if score else (int(alert["score_h"]), int(alert["score_a"]))
    if market == "over":
        selection = str(sh + sa + 0.5)
    elif alert["side"]:
        selection = alert["side"]
    else:
        raise SystemExit("This alert has no team side; use --market over.")
    return {"track": "live", "event_id": alert["event_id"], "market": f"live_{market}", "selection": selection,
            "league": alert["league"], "kickoff_utc": paper.iso(alert["kickoff_utc"]).isoformat(),
            "home": alert["home"], "away": alert["away"], "score_h": sh, "score_a": sa,
            "created_utc": paper.now().isoformat(timespec="seconds"), "odds": odds, "book": "self-entered",
            "units": 1, "status": "open", "alert_id": alert["alert_id"]}

def log_live(args):
    rows = paper.read_ledger()
    if args.mark:
        hit = [r for r in rows if r["track"] == "live" and r["alert_id"] == str(args.mark)]
        if not hit or not args.result:
            raise SystemExit("Use --mark <alert number that you logged> --result won|lost|push")
        for r in hit:
            paper.mark(r, args.result)
        paper.write_ledger(rows)
        return print(f"Marked alert {args.mark} as {args.result}.")
    known = {r["alert_id"]: r for r in read_alerts() if r["target"] != "SKIP"}
    num, odds = args.id, args.odds
    if num is None:
        if not known:
            return print("No live alerts logged yet.")
        for r in list(known.values())[-10:]:
            print(f"  #{r['alert_id']} {r['league']} {r['home']} {r['score_h']}-{r['score_a']} {r['away']} "
                  f"{r['minute']}' | {r['type']} | {r['target']}")
        num = int(input("Alert number: "))
    alert = known.get(str(num))
    if not alert:
        raise SystemExit(f"No loggable alert #{num}")
    if odds is None:
        odds = float(input("Live odds (paper): "))
    if odds <= 1:
        raise SystemExit("Odds must be decimal and above 1.0")
    row = live_row(alert, odds, args.market, args.score)
    if any(r["track"] == "live" and (r["event_id"], r["market"], r["selection"])
           == (row["event_id"], row["market"], row["selection"]) for r in rows):
        return print("Already logged for this match and market.")
    paper.write_ledger(rows + [row])
    print(f"Paper-logged #{num}: {row['home']} v {row['away']} {row['market']} {row['selection']} @{odds}")
