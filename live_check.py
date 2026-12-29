"""Quick live check: type a live price, get BET, FAIR or SKIP, and keep score of your own calls against it.

  python live_check.py serve --port 8765                         the page the Colab cell shows
  python live_check.py list                                      live matches now
  python live_check.py ask Olympiacos btts 1.85 --me bet         the same check as one command
  python live_check.py record                                    settle and compare your calls with the system's

Bets: home, away, home-dnb, away-dnb, btts, btts-no, home-dc, away-dc, no-draw, draw, over-2.5, under-3 and so on.
Matches ESPN does not cover come from the nightly price list, or can be added on the page ahead of time. They get a clock that
runs by itself and buttons for goals and red cards.
Everything else comes from free ESPN data and uses no odds requests. Each check is saved in live_checks.csv, with the price
you typed, because past live prices can't be bought or found anywhere.
"""
import argparse
import csv
import json
import math
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import live_board
import live_model
import star_board
import sync
from core import LIVE_LEAGUES, devig
from live_train import before_kickoff, odds_rows
from settle_live import fetch_final_score

LOG = live_board.APP / "live_checks.csv"
KEPT = live_board.APP / "live_typed.json"       # matches added by hand, and the clock, score and cards of every typed match
PAGE = live_board.APP / "live_check.html"
FIELDS = ["id", "at_ist", "match_id", "league", "home", "away", "minute", "score_h", "score_a", "red_h", "red_a",
          "sh_h", "sh_a", "sot_h", "sot_a", "crn_h", "crn_a", "pre_from", "pre_h", "pre_d", "pre_a",
          "bet", "price", "chance", "lowest", "system", "me", "stake", "note", "ft", "result"]
BET_EDGE, MIN_GAP = 0.05, 0.03      # a BET pays 5% more than fair and beats the price by 3 points: the model's own error is 1 to 2
UNTESTED_EDGE = 0.10                # for leagues that were not in the test
FAIR_COST = 0.03                    # FAIR reaches down to a price that loses 3% in the long run
TOO_GOOD = 0.12                     # a gap this big nearly always means news the feed has not shown yet
EXTREME = 0.93                      # a favourite this strong before kickoff usually has a reason worth checking
ENOUGH = 50                         # decided calls before a record says anything
TYPED = "typed:"                    # match ids of matches typed in by hand
OTHER = "OTHER"                     # league of a typed match that is not on the nightly price list
AHEAD, BEHIND = timedelta(hours=14), timedelta(hours=4)     # which matches of the price list are shown
LIST_AGE = 30 * 60                  # seconds before the price list is downloaded again
LOCK = threading.Lock()

# ---------------------------------------------------------------- bets
def bet_name(bet, home, away):
    fixed = {"home": f"{home} to win", "away": f"{away} to win", "home-dnb": f"{home} Draw No Bet", "away-dnb": f"{away} Draw No Bet",
             "btts": "Both teams to score", "btts-no": "Both teams to score: No", "home-dc": f"{home} or draw",
             "away-dc": f"{away} or draw", "no-draw": f"{home} or {away} (no draw)", "draw": "Draw"}
    if bet in fixed:
        return fixed[bet]
    if spread := handicap(bet):
        return f"{home if spread[0] == 'home' else away} {spread[1]:+g} Asian handicap"
    side, line = goal_line(bet)
    return f"{side.title()} {line:g} goals"

def handicap(bet):
    """home-ah-1 is the home team minus one goal, away-ah+1 the away team plus one."""
    m = re.fullmatch(r"(home|away)-ah([+-]\d+(?:\.(?:25|5|75))?)", bet)
    return (m[1], float(m[2])) if m else None

def quarter_lines(line):
    return (line - 0.25, line + 0.25) if line * 4 % 2 else (line, line)        # Asian quarter lines are two half bets

def goal_line(bet):
    """over-2.5 or under-3. The dash may be missing, as in under2: calls are also typed in by hand."""
    m = re.fullmatch(r"(over|under)-?(\d+(?:\.(?:0|5|25|75))?)", bet)
    if not m:
        raise ValueError(f"Unknown bet: {bet}")
    return m[1], float(m[2])

def outcome(bet, h, a):
    """Profit share for each final score: 1 won, 0.5 half won, 0 stake back, -0.5 half lost, -1 lost. Takes arrays."""
    h, a = np.asarray(h), np.asarray(a)
    yes = {"home": h > a, "away": a > h, "draw": h == a, "home-dc": h >= a, "away-dc": a >= h, "no-draw": h != a,
           "btts": (h > 0) & (a > 0), "btts-no": (h == 0) | (a == 0)}
    if bet in yes:
        return np.where(yes[bet], 1.0, -1.0)
    if bet in ("home-dnb", "away-dnb"):
        return np.sign(h - a) * (1.0 if bet == "home-dnb" else -1.0)
    if spread := handicap(bet):
        lead = h - a if spread[0] == "home" else a - h
        return sum(np.sign(lead + x) for x in quarter_lines(spread[1])) / 2
    side, line = goal_line(bet)
    return sum(np.sign(h + a - x) for x in quarter_lines(line)) / 2 * (1.0 if side == "over" else -1.0)

def menu(goals):
    """Bets on offer in Surya's order: win, Draw No Bet, both to score, Double Chance, goals last."""
    lines = [f"over-{goals + x:g}" for x in (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5)] + [f"under-{goals + x:g}" for x in (0.5, 1, 1.5, 2, 2.5)]
    return ["home", "away", "home-dnb", "away-dnb", "btts", "home-dc", "away-dc", "no-draw", "draw", "btts-no", *lines]

# ---------------------------------------------------------------- the match now
def live_matches():
    live_board.FAILED.clear()
    with ThreadPoolExecutor(max_workers=12) as pool:
        return [m for part in pool.map(live_board.fetch_league, live_board.LEAGUES) for m in part]

def list_path():
    folder = os.environ.get("PAPERBOOK_DIR")
    return (Path(folder) if folder else live_board.APP) / "slate.csv"

def refresh_list():
    """Download the nightly price list if this copy is missing or old. Returns a problem to show, or ''.

    The page has to do this itself: Colab empties the folder when it restarts, and only another cell filled it."""
    path = list_path()
    if path.exists() and time.time() - path.stat().st_mtime < LIST_AGE:
        return ""
    try:
        body = sync._ledger("contents/slate.csv", "application/vnd.github.raw+json")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(path)
        return ""
    except (OSError, SystemExit) as err:
        if path.exists():
            return ""
        return f"Our price list could not be loaded ({err}). Run cell 1 and this cell again."

def on_list(ahead=timedelta(0)):
    """Matches of the nightly price list with a Pinnacle price that kicked off lately or start within this time."""
    try:
        with list_path().open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return []
    now = datetime.now(timezone.utc)
    return [r for r in rows if r.get("p_h") and "no Pinnacle 1X2" not in (r.get("flags") or "")
            and -ahead <= now - datetime.fromisoformat(r["kickoff_utc"]) < BEHIND]

# ---------------------------------------------------------------- matches without live scores
def kept():
    try:
        return json.loads(KEPT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

def keep(change):
    """Apply change(dict) to the saved matches, dropping those that kicked off over a day ago."""
    with LOCK:
        old = datetime.now(timezone.utc) - timedelta(days=1)
        now = {k: v for k, v in kept().items() if datetime.fromisoformat(v["kickoff"]) > old}
        change(now)
        tmp = KEPT.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, ensure_ascii=False), encoding="utf-8")
        tmp.replace(KEPT)

def key_of(league, home, away, kickoff):
    return f"{league}|{home}|{away}|{kickoff}"

def add_match(home, away, at, pre):
    """A match of your own, ahead of time. at: kickoff as HH:MM in India time, today or in the next hours."""
    t = typed_match({"home": home, "away": away, "minute": "1"})
    clock = re.fullmatch(r"(\d{1,2})[:.](\d{2})", str(at or "").strip())
    if not clock or int(clock[1]) > 23 or int(clock[2]) > 59:
        raise ValueError("Type the kickoff as 21:30, in India time.")
    now = datetime.now(live_board.IST)
    start = now.replace(hour=int(clock[1]), minute=int(clock[2]), second=0, microsecond=0)
    start = min((start + timedelta(days=d) for d in (-1, 0, 1)), key=lambda x: abs(x - now - timedelta(hours=9)))    # 3 hours ago to 21 ahead
    p = check_pre(pre)
    if not p:
        raise ValueError("Type the three prices: home, draw, away.")
    names, kickoff = [t["H"]["name"], t["A"]["name"]], start.astimezone(timezone.utc).isoformat()
    key = key_of(OTHER, *names, kickoff)
    keep(lambda d: d.update({key: {"kickoff": kickoff, "home": names[0], "away": names[1], "pre": [f"{v:g}" for v in p]}}))
    return key

def save_state(key, state):
    """The page's clock, score and cards, so a refresh or a restart loses nothing."""
    clean = {k: int(state.get(k) or 0) for k in ("kick", "second", "score_h", "score_a", "red_h", "red_a")}
    kickoff = datetime.fromisoformat(key.split("|")[-1]).isoformat()
    keep(lambda d: d.setdefault(key, {"kickoff": kickoff}).update(state=clean))

def hand_list(live):
    """Matches to follow by hand: started or coming, without live scores, from the price list and your own."""
    saved, out, now = kept(), [], datetime.now(timezone.utc)
    for r in on_list(AHEAD):
        started = datetime.fromisoformat(r["kickoff_utc"]) <= now
        if started or r["league"] not in LIVE_LEAGUES:      # the feed will bring the others at kickoff
            key = key_of(r["league"], r["home"], r["away"], r["kickoff_utc"])
            out.append({"key": key, "league": r["league"], "home": r["home"], "away": r["away"], "kickoff": r["kickoff_utc"],
                        "pre": [f"{1 / max(float(r[k]), 0.001):.2f}" for k in ("p_h", "p_d", "p_a")]})
    for key, v in saved.items():
        if v.get("pre") and now - datetime.fromisoformat(v["kickoff"]) < BEHIND:
            out.append({"key": key, "league": OTHER, "own": True, **{k: v[k] for k in ("home", "away", "kickoff", "pre")}})
    names = [{"home": r["home"], "away": r["away"], "key": r["key"]} for r in out]
    shown = {e["key"] for m in live for e in [live_board.find_watch_entry(m, names)] if e}
    for r in out:
        r["state"] = saved.get(r["key"], {}).get("state")
        r["label"] = f"{datetime.fromisoformat(r['kickoff']).astimezone(live_board.IST):%H:%M} {r['home']} v {r['away']}"
    return sorted((r for r in out if r["key"] not in shown), key=lambda r: r["kickoff"])

def slate_price(m):
    """Pinnacle's fair price from the nightly list, if this match is on it."""
    r = live_board.find_watch_entry(m, on_list(timedelta(hours=1)))
    if not r:
        return None
    over = float(r["p_o25"]) if r.get("p_o25") and "no Pinnacle O2.5" not in r["flags"] else None
    return [float(r["p_h"]), float(r["p_d"]), float(r["p_a"]), 2.5, over]

def espn_price(m):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{LIVE_LEAGUES[m['lg']]}/summary?event={m['id']}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return before_kickoff(odds_rows(json.loads(r.read().decode("utf-8"))))
    except (OSError, ValueError, KeyError, TypeError):
        return None

def is_typed(m):
    return m["id"].startswith(TYPED)

def typed_match(t):
    """What was typed on the page -> a match like the feed's, without shots."""
    def number(key, name, most):
        text = str(t.get(key) or "0").strip()
        if not text.isdigit() or int(text) > most:
            raise ValueError(f"{name} must be a whole number from 0 to {most}.")
        return int(text)
    names = [" ".join(str(t.get(k) or "").split())[:60] for k in ("home", "away")]
    if not all(names) or names[0].lower() == names[1].lower():
        raise ValueError("Type both team names.")
    minute = str(t.get("minute") or "").strip().upper()
    if not minute:
        raise ValueError("Type the minute, or HT at half-time.")
    minute = 45 if minute == "HT" else number("minute", "The minute", 130)
    day = datetime.now(live_board.IST) - timedelta(hours=6)     # a match that runs past midnight keeps one id
    side = lambda i, k: {"name": names[i], "full_name": names[i], "g": number(f"score_{k}", "The score", 15),
                         "red": number(f"red_{k}", "Red cards", 5), "sh": 0, "sot": 0, "crn": 0}
    return {"id": f"{TYPED}{day:%Y%m%d}:{names[0].lower()}|{names[1].lower()}", "lg": str(t.get("league") or OTHER)[:8],
            "min": minute, "clk": f"{minute}'", "H": side(0, "h"), "A": side(1, "a")}

def price_before(m, typed=None):
    """-> ([home, draw, away, goal line, over], where it came from) or (None, '')."""
    if typed:
        p = devig(typed)
        return ([*(float(v) for v in p), None, None], "you") if p is not None else (None, "")
    for source, name in ((slate_price, "Pinnacle"), *([] if is_typed(m) else [(espn_price, "ESPN")])):
        p = source(m)
        if p:
            return p, name
    return None, ""

# ---------------------------------------------------------------- the answer
def chances(m, pre, model, shots=None):
    """bet -> (win share, lose share) at the end of 90 minutes, from the match state now."""
    side = lambda s: {k: np.array([float(m[s][k])]) for k in ("g", "red", "sh", "sot", "crn")}
    if shots is None:
        shots = has_shots(m)
    line, over = (2.5, live_model.usual_over(*pre[:3])) if pre[4] is None else (pre[3], pre[4])
    rate_h, rate_a = live_model.rates(pre[0], pre[2], over, line)
    grid, h, a = live_model.finals(model, [m["min"]], rate_h, rate_a, side("H"), side("A"), shots)
    out = {}
    for bet in menu(m["H"]["g"] + m["A"]["g"]):
        x = outcome(bet, h, a)
        out[bet] = float((grid * np.clip(x, 0, 1)).sum()), float((grid * np.clip(-x, 0, 1)).sum())
    return out

def has_shots(m):
    return m["H"]["sh"] + m["A"]["sh"] > 0

def lowest(chance, tested=True):
    """Lowest price that is a BET, rounded up to the cent. A refund counts as no bet at all."""
    need = min(chance / (1 + (BET_EDGE if tested else UNTESTED_EDGE)), chance - MIN_GAP)
    return math.ceil(100 / need - 1e-9) / 100 if need > 0.01 else None

def no_answer(m, model):
    """Why the model can't judge this match now, or None."""
    lead = abs(m["H"]["g"] - m["A"]["g"])
    if m["min"] < live_model.FIRST_MINUTE:
        return f"It's only minute {m['min']}. The check starts at minute {live_model.FIRST_MINUTE}."
    if m["min"] > live_model.LAST_MINUTE:
        return f"After minute {live_model.LAST_MINUTE} one attack decides it and stoppage time is unknown. No answer this late."
    if abs(m["H"]["red"] - m["A"]["red"]) > 1:
        return "Two red cards more for one team is too rare in the past matches to give an honest number."
    if lead >= 4:
        return "A lead of four or more is too rare in the past matches to give an honest number."
    return None

def why(m, bet, chance, price, plain):
    """One plain reason: what the price asks for against our number, and what drives it."""
    asks = 1 / price
    text = f"{price:.2f} needs it to win {asks:.0%} of the time. We make it {chance:.0%}"
    H, A = m["H"], m["A"]
    moved = chance - plain
    if H["red"] != A["red"]:
        text += f", with {H['name'] if H['red'] > A['red'] else A['name']} a man down"
    elif abs(moved) >= 0.02:
        text += f", and the shots so far move it {'up' if moved > 0 else 'down'} by {abs(moved) * 100:.0f} points"
    elif bet == "btts" and H["g"] + A["g"] == 0:
        text += f", because both teams still need a goal after minute {m['min']}"
    elif bet == "btts" and 0 in (H["g"], A["g"]):
        text += f", because {H['name'] if H['g'] == 0 else A['name']} still have to score"
    else:
        text += f" from the price before kickoff, the score and {90 - m['min']} minutes left"
    return text + "."

def judge(m, bet, price, pre, model):
    """-> dict(system, chance, lowest, reason, warnings, all bets)."""
    if pre is None:
        return {"system": "NO ANSWER", "reason": "No price from before kickoff was found, and the check needs it to know how strong the "
                "teams are. Type the three prices from before kickoff below and check again.", "warnings": [], "need_pre": True}
    stop = no_answer(m, model)
    if stop:
        return {"system": "NO ANSWER", "reason": stop, "warnings": []}
    tested = m["lg"] in model["test"]["leagues"]
    shares = chances(m, pre, model)
    if bet not in shares:       # a goal line that is not on the menu
        raise ValueError("That goal line is already decided or too far away. Pick another one.")
    fair = {b: w / (w + l) for b, (w, l) in shares.items() if w + l > 1e-6}
    w, l = chances(m, pre, model, shots=False)[bet]
    c, need = fair[bet], lowest(fair[bet], tested)
    warnings = []
    if not has_shots(m):
        warnings.append(f"{'A typed match has no shots' if is_typed(m) else 'ESPN shows no shots for this match'}, "
                        "so the answer uses the score, cards and time only.")
    if not tested:
        warnings.append(f"This league was not in the test, so trust the chance less. A BET must pay {UNTESTED_EDGE:.0%} more than fair here, not {BET_EDGE:.0%}.")
    if max(pre[:3]) > EXTREME:
        warnings.append(f"The price before kickoff made one team {max(pre[:3]):.0%} to win. That is rare but can be right, for example "
                        "when the other side fields a youth team. Check the team news before you trust it.")
    if c > 0.995:
        return {"system": "NO ANSWER", "reason": "This bet is already won or nearly certain on the score we have. Check the score on your screen.", "warnings": warnings}
    reason, gap = why(m, bet, c, price, w / (w + l)), c - 1 / price
    if gap > TOO_GOOD:
        system = "SKIP"
        reason = (f"{price:.2f} is far too good for a {c:.0%} chance. The bookmaker probably knows something "
                  f"{'we were not told' if is_typed(m) else 'our feed does not show yet'}, such as a goal, a red card or an injury. "
                  "Check the screen and what you typed, then run it again.")
    elif need and price >= need:
        system = "BET"
    elif c * price >= 1 - FAIR_COST:
        cost = (1 - c * price) * 100
        system = "FAIR"
        reason += (f" About the right price, so your read decides. Long run it {'costs' if cost > 0 else 'earns'} about "
                   f"₹{abs(cost):.0f} per ₹100." if abs(cost) >= 0.5 else " Exactly the right price, so your read decides.")
    else:
        system = "SKIP"
        reason += f" It may well land, but at this price it loses about ₹{(1 - c * price) * 100:.0f} per ₹100 in the long run."
    return {"system": system, "chance": round(c, 4), "lowest": need, "reason": reason, "warnings": warnings,
            "others": [{"bet": b, "name": bet_name(b, m["H"]["name"], m["A"]["name"]), "chance": round(p, 3), "lowest": lowest(p, tested)}
                       for b, p in fair.items() if 0.08 < p < 0.97]}

# ---------------------------------------------------------------- saved checks
def read_log():
    if not LOG.exists():
        return []
    with LOG.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def write_log(rows):
    tmp = LOG.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LOG)

def check(match_id, league, bet, price, me, note="", typed=None, manual=None):
    """One full check: fetch, judge, save. me is 'BET' or 'PASS'. manual: a match typed in by hand instead of the feed's."""
    price = float(price)
    if not 1.01 <= price <= 100:
        raise ValueError("The price must be a decimal price such as 1.85.")
    if me not in ("BET", "PASS"):
        raise ValueError("Pick your own call first: bet or pass.")
    if manual is not None:
        m = typed_match(manual)
    elif league not in LIVE_LEAGUES:
        raise ValueError(f"Unknown league: {league}")
    else:
        m = next((x for x in live_board.fetch_league((league, LIVE_LEAGUES[league])) if x["id"] == str(match_id)), None)
    if not m:
        raise ValueError("This match is not live on ESPN right now. Refresh the list.")
    bet_name(bet, "", "")           # refuses an unknown bet
    pre, source = price_before(m, typed)
    r = judge(m, bet, price, pre, live_model.load())
    H, A = m["H"], m["A"]
    now = datetime.now(live_board.IST)
    row = {"id": f"{now:%y%m%d%H%M%S%f}", "at_ist": f"{now:%Y-%m-%d %H:%M:%S}", "match_id": m["id"], "league": m["lg"],
           "home": H["name"], "away": A["name"], "minute": m["min"], "score_h": H["g"], "score_a": A["g"],
           **{f"{k}_{s.lower()}": m[s][k] for k in ("red", "sh", "sot", "crn") for s in ("H", "A")},
           "pre_from": source, **({f"pre_{k}": round(v, 4) for k, v in zip("hda", pre)} if pre else {}),
           "bet": bet, "price": price, "chance": r.get("chance", ""), "lowest": r.get("lowest") or "", "system": r["system"],
           "me": me, "note": note.strip()[:200]}
    with LOCK:
        write_log([*read_log(), row])
    return {**r, "id": row["id"], "me": me, "bet": bet_name(bet, H["name"], A["name"]), "price": price, "pre_from": source,
            "match": f"{H['name']} {H['g']}-{A['g']} {A['name']}", "clock": m["clk"], "typed": is_typed(m),
            "shots": f"Shots {H['sh']}-{A['sh']}, on target {H['sot']}-{A['sot']}" if has_shots(m) else ""}

def save_stake(check_id, stake):
    stake = float(stake)
    if stake < 0:
        raise ValueError("The stake can't be negative.")
    with LOCK:
        rows = read_log()
        row = next((r for r in rows if r["id"] == check_id), None)
        if not row:
            raise ValueError("That check is not in the log.")
        row["stake"] = f"{stake:g}"
        write_log(rows)

def grade(r, h, a):
    r["ft"], r["result"] = f"{h}-{a}", f"{float(outcome(r['bet'], h, a)) + 0.0:g}"

def save_final(match_id, h, a):
    """Final score of a typed match. Typing it again corrects it."""
    if not all(str(v).strip().isdigit() and int(v) <= 30 for v in (h, a)):
        raise ValueError("Type both final scores as whole numbers.")
    with LOCK:
        rows = read_log()
        mine = [r for r in rows if r["match_id"] == match_id and match_id.startswith(TYPED)]
        if not mine:
            raise ValueError("That typed match is not in the log.")
        for r in mine:
            grade(r, int(h), int(a))
        write_log(rows)

def unfinished(rows):
    """Typed matches still waiting for a final score, newest first."""
    return [{"id": i, "home": r["home"], "away": r["away"], "day": r["at_ist"][:10]} for i, r in
            reversed({r["match_id"]: r for r in rows if r["match_id"].startswith(TYPED) and not r["result"]}.items())]

def settle():
    """Fill in the final score and result of every finished match in the feed. Returns all rows."""
    todo = {(r["match_id"], r["league"]) for r in read_log() if not r["result"] and not r["match_id"].startswith(TYPED)}
    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool:
            scores = dict(pool.map(fetch_final_score, todo))
        with LOCK:
            rows = read_log()
            for r in rows:
                ft = scores.get(r["match_id"])
                if ft and not r["result"]:
                    grade(r, *ft)
            write_log(rows)
    return read_log()

# ---------------------------------------------------------------- your calls against the system's
def profit(r):
    """Profit on a stake of 1."""
    x = float(r["result"])
    return x * (float(r["price"]) - 1) if x > 0 else x

def tally(rows):
    done = [r for r in rows if r["result"]]
    decided = [r for r in done if float(r["result"]) != 0]
    rated = [r for r in decided if r["chance"]]
    return {"calls": len(rows), "waiting": len(rows) - len(done), "decided": len(decided), "won": sum(float(r["result"]) > 0 for r in decided),
            "expected": sum(float(r["chance"]) for r in rated), "rated": len(rated), "rated_won": sum(float(r["result"]) > 0 for r in rated),
            "profit": sum(profit(r) for r in done), "settled": len(done)}

def compare(rows):
    """Your calls next to the system's. Only the first check of a bet counts: later ones are made knowing our answer."""
    firsts = {}
    for r in rows:
        if r["system"] != "NO ANSWER":
            firsts.setdefault((r["match_id"], r["bet"]), r)
    pick = lambda me, system: tally([r for r in firsts.values() if me in (None, r["me"] == "BET") and system in (None, r["system"] == "BET")])
    placed = [r for r in rows if r["stake"] and float(r["stake"]) > 0]
    done = [r for r in placed if r["result"]]
    return {"you": pick(True, None), "system": pick(None, True), "both": pick(True, True), "only you": pick(True, False),
            "only system": pick(False, True), "neither": pick(False, False),
            "placed": {"n": len(placed), "staked": sum(float(r["stake"]) for r in done),
                       "profit": sum(profit(r) * float(r["stake"]) for r in done)}}

def record_lines(c):
    def line(name, t):
        if not t["calls"]:
            return f"{name}: none yet."
        text = f"{name}: {t['calls']} bet{'s' * (t['calls'] != 1)}" + (f", {t['waiting']} still waiting" if t["waiting"] else "")
        if t["decided"]:
            text += (f". Won {t['won']} of {t['decided']} ({t['won'] / t['decided']:.0%}), "
                     f"{'profit' if t['profit'] >= 0 else 'loss'} ₹{abs(t['profit']) / t['settled'] * 100:.0f} per ₹100 staked")
        return text + "."
    you, system = c["you"], c["system"]
    out = [line("You said bet", you), line("System said BET", system), line("Both said bet", c["both"]), line("Only you said bet", c["only you"]),
           line("Only the system said BET", c["only system"]), line("Skipped by both (if you had bet them)", c["neither"])]
    p = c["placed"]
    if p["n"]:
        out.append(f"Real stakes you typed: {p['n']}. " + (f"₹{p['staked']:.0f} settled, {'profit' if p['profit'] >= 0 else 'loss'} ₹{abs(p['profit']):.0f}."
                                                           if p["staked"] else "None settled yet."))
    if you["rated"] >= ENOUGH:
        gap = (you["rated_won"] - you["expected"]) / you["rated"]
        noise = 1 / math.sqrt(you["rated"])         # about two standard errors
        out.append(f"Your gut against our numbers: your bets won {gap * 100:+.0f} points compared with the chances we gave them. "
                   + ("That is more than luck usually explains, so your read deserves weight." if gap > noise else
                      "That is worse than luck usually explains, so follow the numbers more." if gap < -noise else
                      "That is still within luck, so neither side has won yet."))
    else:
        out.append(f"Your gut score needs {ENOUGH} finished bets to mean anything. You have {you['rated']}.")
    return out

# ---------------------------------------------------------------- page and commands
def bets_on(home, away, goals):
    return [[b, bet_name(b, home, away)] for b in menu(goals)]

def star(m, watch):
    """(bet, words) of the live board's star on this match, or (None, '')."""
    signals = live_board.analyze(m, watch)
    if not signals:
        return None, ""
    kind, family, team, _ = star_board.split_signal(signals[0])
    side = "away" if team == m["A"]["name"] else "home"
    me, them = (m["A"], m["H"]) if side == "away" else (m["H"], m["A"])
    market = star_board.market(family, me["g"], them["g"])
    bet = {"BTTS Yes": "btts", "Double chance": f"{side}-dc", "DNB": f"{side}-dnb"}.get(market) or f"over-{m['H']['g'] + m['A']['g'] + 0.5:g}"
    return bet, f"Live board star: {kind}, {bet_name(bet, m['H']['name'], m['A']['name'])}"

def check_pre(values):
    """Three typed prices from before kickoff -> floats, or None when left empty."""
    try:
        typed = [float(str(v).strip().replace(",", ".")) for v in values or [] if str(v).strip()]
    except ValueError:
        raise ValueError("The prices from before kickoff must be numbers such as 1.85.") from None
    if typed and (len(typed) != 3 or min(typed) <= 1):
        raise ValueError("Type all three prices from before kickoff: home, draw, away.")
    if typed and not 0.97 < sum(1 / v for v in typed) < 1.25:
        raise ValueError("Those three prices don't fit together. Check the prices from before kickoff: home, draw, away.")
    return typed or None

def matches():
    problem = refresh_list()
    rows, watch, out = live_matches(), live_board.load_live_watch(), []
    for m in rows:
        bet, words = star(m, watch)
        out.append({"id": m["id"], "league": m["lg"], "star": bet, "why": words,
                    "label": f"{'★ ' if bet else ''}{m['clk']} {m['H']['name']} {m['H']['g']}-{m['A']['g']} {m['A']['name']} ({m['lg']})",
                    "bets": bets_on(m["H"]["name"], m["A"]["name"], m["H"]["g"] + m["A"]["g"])})
    out.sort(key=lambda x: (not x["star"], x["league"], x["label"]))
    return {"failed": len(live_board.FAILED), "leagues": len(live_board.LEAGUES), "problem": problem, "matches": out, "listed": hand_list(rows)}

def answer(path, body):
    if path == "/matches":
        return matches()
    if path == "/add":
        return {"key": add_match(body.get("home"), body.get("away"), body.get("at"), body.get("pre"))}
    if path == "/keep":
        save_state(body["key"], body["state"])
        return {"saved": True}
    if path == "/forget":
        keep(lambda d: d.pop(body["key"], None))
        return {"saved": True}
    if path == "/bets":
        m = typed_match({**body, "minute": "45", "home": body.get("home") or "Home", "away": body.get("away") or "Away"})
        return {"bets": bets_on(m["H"]["name"], m["A"]["name"], m["H"]["g"] + m["A"]["g"])}
    if path == "/check":
        return check(body.get("match"), body.get("league"), body["bet"], body["price"], body.get("me"), body.get("note") or "",
                     check_pre(body.get("pre")), body.get("manual"))
    if path == "/final":
        save_final(body["id"], body["home"], body["away"])
        return {"saved": True}
    if path == "/stake":
        save_stake(body["id"], body["stake"])
        return {"saved": True}
    if path == "/record":
        rows = settle()
        return {"lines": record_lines(compare(rows)), "unfinished": unfinished(rows)}
    return None

class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html")
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        try:
            found = answer(self.path, json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"))
            self.reply(200 if found is not None else 404, found if found is not None else {"error": "Not found"})
        except (ValueError, KeyError, TypeError) as err:
            self.reply(400, {"error": str(err) if isinstance(err, ValueError) else "Something in the form is missing."})
        except OSError as err:
            self.reply(500, {"error": f"Could not save or load: {err}"})

    def log_message(self, *args):
        pass

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve").add_argument("--port", type=int, default=8765)
    sub.add_parser("list")
    sub.add_parser("record")
    ask = sub.add_parser("ask")
    ask.add_argument("team")
    ask.add_argument("bet")
    ask.add_argument("price", type=float)
    ask.add_argument("--me", choices=["bet", "pass"], required=True, help="your own call, before you see the answer")
    ask.add_argument("--pre", nargs=3, type=float, metavar=("HOME", "DRAW", "AWAY"), help="prices before kickoff, if none are found")
    ask.add_argument("--note", default="")
    a = ap.parse_args()
    if a.cmd == "serve":
        print(f"Quick live check on port {a.port}", flush=True)
        return ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
    if a.cmd == "record":
        return print("\n".join(record_lines(compare(settle()))))
    rows = live_matches()
    if a.cmd == "list":
        return print("\n".join(f"{m['lg']:<5}{m['clk']:<5}{m['H']['name']} {m['H']['g']}-{m['A']['g']} {m['A']['name']}" for m in rows) or "No live matches.")
    found = [m for m in rows if any(a.team.lower() in m[s][k].lower() for s in "HA" for k in ("name", "full_name"))]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} live matches fit '{a.team}'. Use the list command to see the names.")
    try:
        r = check(found[0]["id"], found[0]["lg"], a.bet, a.price, a.me.upper(), a.note, a.pre)
    except ValueError as err:
        raise SystemExit(str(err))
    print(f"{r['system']}: {r['bet']} at {r['price']:.2f} ({r['clock']} {r['match']})\n{r['reason']}")
    if r.get("lowest"):
        print(f"Chance {r['chance']:.0%}, bet only at {r['lowest']:.2f} or higher.")
    print("\n".join(r["warnings"]))

if __name__ == "__main__":
    main()
