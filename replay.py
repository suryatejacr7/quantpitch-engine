"""Replay the live board's signals on finished matches and write star_record.json.

  python replay.py 202610 202611 202612

Free ESPN commentary gives the minute of every shot, corner, card and goal, so the board's own rules can
be run minute by minute. Matches whose rebuilt totals disagree with the final stats are left out.
CLASS_GAP signals need pre-match odds and are not replayed.
"""
import gzip
import json
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import live_board
import star_board
from core import LIVE_LEAGUES
from settle_live import grade_alert

API = "https://site.api.espn.com/apis/site/v2/sports/soccer"
GOAL = {"goal", "goal---header", "goal---volley", "goal---free-kick", "penalty---scored"}
ON_TARGET = GOAL | {"shot-on-target", "penalty---saved"}
SHOT = ON_TARGET | {"shot-off-target", "shot-blocked", "shot-hit-woodwork", "penalty---missed",
                    "penalty---hit-woodwork"}

def get(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=20) as r:
                body = r.read()
            return json.loads(gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body)
        except (OSError, ValueError):
            time.sleep(1 + attempt)
    return {}

def finished(item):
    (code, slug), month = item
    events = get(f"{API}/{slug}/scoreboard?dates={month}&limit=300").get("events", [])
    return [(code, slug, e) for e in events if e["status"]["type"].get("name") in ("STATUS_FULL_TIME", "STATUS_FINAL")]

def load(item):
    """One finished match -> teams, final score, final stats and timed events."""
    code, slug, e = item
    plays = [c["play"] | {"minute": c["time"].get("displayValue")}
             for c in get(f"{API}/{slug}/summary?event={e['id']}").get("commentary", []) if c.get("play")]
    side = {c["homeAway"]: c for c in e["competitions"][0]["competitors"]}
    return {"id": e["id"], "lg": code, "date": e["date"][:10],
            "names": {k: c["team"]["displayName"] for k, c in side.items()},
            "ft": {k: int(c["score"]) for k, c in side.items()},
            "stats": {k: {s["name"]: s.get("displayValue") for s in c.get("statistics", [])} for k, c in side.items()},
            "events": [(p["minute"], p["type"].get("type", ""), (p.get("team") or {}).get("displayName")) for p in plays]}

def rebuild(m):
    """Timed counts as [(minute, side, Counter)], or None when they disagree with the final stats."""
    side_of = {name: k for k, name in m["names"].items()}
    flip = {"home": "away", "away": "home"}
    for own_goal_to_opponent in (True, False):    # the feed is not consistent about who owns an own goal
        out, total = [], {"home": Counter(), "away": Counter()}
        for clock, kind, team in m["events"]:
            side, minute = side_of.get(team), re.match(r"\d+", clock or "")
            if not side or not minute:
                continue
            c = Counter(g=int(kind in GOAL), sot=int(kind in ON_TARGET), sh=int(kind in SHOT),
                        crn=int(kind == "corner-awarded"), red=int(kind == "red-card"))
            if kind == "own-goal":
                side = flip[side] if own_goal_to_opponent else side
                c["g"] = 1
            out.append((int(minute[0]), side, c))
            total[side].update(c)
        if all(total[k]["g"] == m["ft"][k] for k in total):
            break
    else:
        return None
    try:
        good = all(abs(total[k]["sot"] - float(m["stats"][k]["shotsOnTarget"])) <= 1
                   and abs(total[k]["sh"] - float(m["stats"][k]["totalShots"])) <= 3 for k in total)
    except (KeyError, TypeError, ValueError):
        return None
    return out if good and total["home"]["sh"] + total["away"]["sh"] else None

def snapshot(m, events, minute):
    """The match as live_board.fetch_league would have shown it at this minute."""
    now = {"home": Counter(), "away": Counter()}
    for at, side, c in events:
        if at <= minute:
            now[side].update(c)
    block = lambda k: {"name": m["names"][k], "full_name": m["names"][k], **{x: now[k][x] for x in ("g", "sot", "sh", "crn", "red")},
                       "p": round(now[k]["sot"] * 3 + now[k]["sh"] + now[k]["crn"] * 1.5, 1)}
    return {"id": m["id"], "lg": m["lg"], "min": minute, "clk": f"{minute}'", "H": block("home"), "A": block("away")}

def alerts(m, events):
    """First appearance of each signal, graded like settle_live.py: [(family, baseline, outcome)]."""
    seen, out = set(), []
    for minute in range(5, 81):
        s = snapshot(m, events, minute)
        for text in live_board.analyze(s):
            _, family, _, key = star_board.split_signal(text)
            if key in seen:
                continue
            seen.add(key)
            row = {"score_h": s["H"]["g"], "score_a": s["A"]["g"], "signal_key": key, "minute": minute,
                   "alert_score": f"{s['H']['g']}-{s['A']['g']}", "home": m["names"]["home"], "away": m["names"]["away"]}
            outcome = grade_alert(row, m["ft"]["home"], m["ft"]["away"])[1]
            out.append((*star_board.rate(row), outcome))
    return out

def main(months):
    with ThreadPoolExecutor(16) as pool:
        found = [x for part in pool.map(finished, [(lg, mo) for lg in LIVE_LEAGUES.items() for mo in months]) for x in part]
        matches = list(pool.map(load, found))
    tally, used, through = defaultdict(lambda: [0, 0, 0.0]), 0, ""
    for m in matches:
        events = rebuild(m)
        if events is None:
            continue
        used, through = used + 1, max(through, m["date"])
        for family, base, outcome in alerts(m, events):
            if outcome != "PUSH":
                t = tally[family]
                t[0] += 1
                t[1] += outcome == "WIN"
                t[2] += base
    if not used:
        raise SystemExit("No usable matches: star_record.json left as it was.")
    signals = {k: [n, w, round(b / n, 4)] for k, (n, w, b) in sorted(tally.items())}
    star_board.RECORD.write_text(json.dumps({"through": through, "matches": used, "signals": signals}, indent=2) + "\n")
    print(f"{used} of {len(matches)} matches usable, through {through}")
    for k, (n, w, b) in signals.items():
        print(f"  {k:<15} won {w / n:.0%} of {n} | ordinary match {b:.0%}")

if __name__ == "__main__":
    if not sys.argv[1:] or not all(re.fullmatch(r"\d{6}", a) for a in sys.argv[1:]):
        raise SystemExit(__doc__)
    main(sys.argv[1:])
