"""Live board with phone notifications and a verified section. Uses no Odds API credits.

  python star_board.py --watch 60          scan every 60s, notify new stars
  python star_board.py                     scan once
  python star_board.py --test              send a test notification
  python star_board.py --check-leagues     show which leagues publish live stats
  python star_board.py --audit             estimated chance against real results since the replay

Set NTFY_TOPIC to a long private name and subscribe to it in the ntfy app. Without it nothing is sent.
The first part of the screen is live_board.py unchanged. live_board.py itself still runs on its own.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime

import comeback
import live_board
from core import LIVE_LEAGUES, STARS_FAILED, STARS_UNTESTED

NTFY_URL = os.environ.get("NTFY_URL", "https://ntfy.sh")
SETTLED = live_board.APP / "board_alerts_settled.csv"
RECORD = live_board.APP / "star_record.json"   # written by replay.py
MATCH_GOALS = 2.75      # average goals per match, used for the "ordinary match" baseline
PRIOR = 20              # settled alerts needed before the record counts as much as the baseline
TARGET_EV = 0.03
MIN_CHANCE = 0.70       # verified stars won 91 of 111 (82%) in the replay from 22 Nov 2026 on
FAIL_ALERT_AFTER = 5    # scans in a row with no league reachable

# ---------------------------------------------------------------- chance and minimum price
def split_signal(text):
    """'EARLY_PUSH -> Arsenal: ML' -> (type, family, team or '', log key as in live_board)."""
    kind, _, rest = text.partition(" -> ")
    kind = kind.strip()
    if kind.startswith("OPEN_"):
        return kind, kind, "", kind
    return kind, kind.split("[")[0], rest.split(":")[0].strip(), text.split(":")[0].strip()

def goals_left(minute):
    """Share of a match's goals still to come (about 45% fall in the first half)."""
    return 0.45 * (45 - minute) / 45 + 0.55 if minute <= 45 else max(0.0, 0.55 * (93 - minute) / 48)

def baseline(family, minute, mine, other):
    """Chance in an ordinary, evenly matched game from this minute and score. DNB is given no draw."""
    rate = MATCH_GOALS * goals_left(minute)
    if family == "OPEN_GAME":
        return 1 - math.exp(-rate)
    if family == "OPEN_BTTS":
        return math.prod(1 if g else 1 - math.exp(-rate / 2) for g in (mine, other))
    pois = [math.exp(-rate / 2) * (rate / 2) ** k / math.factorial(k) for k in range(10)]
    win = draw = 0.0
    for i, p in enumerate(pois):
        for j, q in enumerate(pois):
            diff = mine + i - other - j
            win += p * q * (diff > 0)
            draw += p * q * (diff == 0)
    if market(family, mine, other) != "DNB":
        return win + draw
    return win / (1 - draw) if draw < 1 else 0.5

def market(family, mine, other):
    """The same market settle_live.py grades."""
    if family == "OPEN_GAME":
        return f"Over {mine + other + 0.5}"
    if family == "OPEN_BTTS":
        return "BTTS Yes"
    trailing = family == "TRAILING_SIEGE" or (family == "CLASS_GAP_HT" and mine < other)
    return "Double chance" if trailing else "DNB"

def settled_since_replay():
    """Live alerts settled after the replay ended, so nothing is counted twice."""
    if not SETTLED.exists():
        return []
    since = json.loads(RECORD.read_text(encoding="utf-8"))["through"] if RECORD.exists() else ""
    with SETTLED.open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["logged_at_ist"][:10] > since
                and not r["signal_key"].startswith(comeback.KEY)]    # it has its own estimate

def rate(row):
    """(family, baseline) of one settled alert."""
    _, family, team, _ = split_signal(row["signal_key"])
    h, a = (int(v) for v in row["alert_score"].split("-"))
    mine, other = (a, h) if team and team == row["away"] else (h, a)
    return family, baseline(family, int(row["minute"]), mine, other)

def load_records():
    """family -> (decided, won, average baseline): the replay plus live alerts settled since."""
    out = defaultdict(lambda: [0, 0, 0.0])
    if RECORD.exists():
        for family, (n, won, avg) in json.loads(RECORD.read_text(encoding="utf-8"))["signals"].items():
            out[family] = [n, won, n * avg]
    for r in settled_since_replay():
        if r["outcome"] == "PUSH":
            continue
        family, base = rate(r)
        rec = out[family]
        rec[0] += 1
        rec[1] += r["outcome"] == "WIN"
        rec[2] += base
    return {k: (n, w, b / n) for k, (n, w, b) in out.items()}

def chance(family, base, records):
    """Baseline moved by how far this signal has beaten its own baseline, damped for small samples."""
    logit = lambda p: math.log(p / (1 - p))
    base = min(max(base, 0.02), 0.98)
    n, won, avg = records.get(family, (0, 0, 0.5))
    if not n:
        return base
    lift = logit((won + 1) / (n + 2)) - logit(min(max(avg, 0.02), 0.98))
    x = logit(base) + lift * n / (n + PRIOR)
    return 1 / (1 + math.exp(-x))

# ---------------------------------------------------------------- verified checks
def bet_of(family, m, home):
    """The star's market under its name in live_check."""
    me, them = (m["H"], m["A"]) if home else (m["A"], m["H"])
    kind, side = market(family, me["g"], them["g"]), "home" if home else "away"
    return {"BTTS Yes": "btts", "Double chance": f"{side}-dc", "DNB": f"{side}-dnb"}.get(kind) or f"over-{m['H']['g'] + m['A']['g'] + 0.5:g}"

def review(match, text, records, held, view=None):
    """One star -> dict with market, chance, minimum odds, pros, cons and verified True/False.

    view: a live_view.View. Its chance counts the strength of the teams; without a price from before kickoff the record of the signal is used."""
    kind, family, team, key = split_signal(text)
    home = not team or team == match["H"]["name"]
    me, them = (match["H"], match["A"]) if home else (match["A"], match["H"])
    minute = match["min"]
    bet = bet_of(family, match, home)
    known = view.chances(match) if view else {}
    p = known.get(bet) or chance(family, baseline(family, minute, me["g"], them["g"]), records)
    n, won, avg = records.get(family, (0, 0, 0.0))
    pros, cons = [], []
    def check(ok, good, bad):
        (pros if ok else cons).append(good if ok else bad)
        return ok
    checks = [
        check(p >= MIN_CHANCE, f"estimated chance {p:.0%}", f"estimated chance only {p:.0%}"),
        check(held, "still on after a second look", "just appeared, waiting for a second look"),
    ]
    if match["lg"] in STARS_FAILED:
        checks.append(check(False, "", "stars did badly in this league's test, so don't bet it"))
    elif match["lg"] in STARS_UNTESTED:
        cons.append("star rules could not be tested in this league")
    if view and bet not in known:
        checks.append(check(False, "", "rough estimate: no price from before kickoff, or a state too rare to judge"))
    # Shown to help you judge. They did not improve results in the replay, so they do not decide.
    if n:
        check(won / n > avg, f"this signal won {won / n:.0%} of {n} past alerts", f"this signal won only {won / n:.0%} of {n}")
    check(minute <= 70, f"{max(0, 90 - minute)} minutes plus stoppage left", "little time left")
    if team:
        lead = me["sot"] - them["sot"]
        check(lead >= 2, f"{lead} more shots on target", f"shots on target lead is only {lead}")
        check(me["red"] <= them["red"], "no extra red card", "has more red cards")
    else:
        check(min(me["sot"], them["sot"]) >= 2, "both teams are getting shots on target",
              "one team is barely shooting on target")
    lowest = view.lowest(match, p) if view else (1 + TARGET_EV) / p
    return {"key": (match["id"], key), "match": match, "kind": kind, "team": team, "text": text, "bet": bet,
            "market": market(family, me["g"], them["g"]), "chance": p, "min_odds": lowest or 99.0,
            "also": view.also(match, known, bet) if known else "",
            "pros": pros, "cons": cons, "verified": all(checks), "waiting": checks[0] and all(checks[2:]) and not held}

def bet_line(r):
    pick = f"{r['team']} {r['market']}" if r["team"] else r["market"]
    line = f"{pick} | chance {r['chance']:.0%} | {comeback.two_prices(r['chance'], r['min_odds'])}"
    if r.get("price"):
        line += f" | DraftKings paid {r['price']:.2f} soon after it appeared"
    return line

def status_line(r):
    """First line of the phone message for a star that is not verified, so it doesn't read like a tip."""
    if r["waiting"]:
        return "WAIT, not a bet yet. A VERIFIED message follows if it still holds at the next look."
    return "DON'T BET, for information only."

def match_line(m):
    return f"{m['lg']} {m['clk']} {m['H']['name']} {m['H']['g']}-{m['A']['g']} {m['A']['name']}"

def print_verified(reviews):
    good = [r for r in reviews if r["verified"]]
    print(f"\n=== VERIFIED ({len(good)} of {len(reviews)} stars) === extra checks passed, not a sure bet")
    for r in sorted(reviews, key=lambda r: (not r["verified"], -r["chance"])):
        print(f"{'[OK]' if r['verified'] else '[--]'} {match_line(r['match'])} | {r['kind']}")
        print(f"     {bet_line(r)}")
        if r["also"]:
            print(f"     {r['also']}")
        print(f"     + {'; '.join(r['pros']) or 'none'}")
        if r["cons"]:
            print(f"     - {'; '.join(r['cons'])}")

# ---------------------------------------------------------------- notifications
def send(title, message, priority=3, topic=None):
    """Push through ntfy. True when it was accepted."""
    topic = topic or os.environ.get("NTFY_TOPIC")
    if not topic:
        return False
    body = json.dumps({"topic": topic, "title": title, "message": message, "priority": priority}).encode()
    req = urllib.request.Request(NTFY_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status == 200
    except OSError as err:
        print(f"[!] Notification not sent, will retry: {type(err).__name__}")
        return False

class Notifier:
    """One message per new star and one more when it is verified. Unsent messages are retried."""

    def __init__(self, already_logged, verified_only=False, sender=send):
        self.starred = set(already_logged)
        self.verified, self.verified_only, self.sender = set(), verified_only, sender

    def update(self, reviews):
        for r in reviews:
            key, m = r["key"], match_line(r["match"])
            if r["verified"] and key not in self.verified:
                text = "\n".join(filter(None, (bet_line(r), r["also"], f"+ {'; '.join(r['pros'])}", r["text"])))
                if self.sender(f"VERIFIED {m}", text, 5):
                    self.verified.add(key)
                    self.starred.add(key)
            elif key not in self.starred and not self.verified_only:
                text = f"{status_line(r)}\n{bet_line(r)}\n- {'; '.join(r['cons'])}\n{r['text']}"
                if self.sender(f"* {m}", text, 3):
                    self.starred.add(key)

    def update_small(self, alerts):
        for a in alerts:
            if a["key"] not in self.starred and self.sender(f"{a['kind']} {match_line(a['match'])}", a["text"], 4):
                self.starred.add(a["key"])

    def update_comebacks(self, alerts):
        for r in alerts:
            if r["key"] not in self.starred and self.sender(f"FAVOURITE BEHIND {match_line(r['match'])}", r["text"], 4):
                self.starred.add(r["key"])

def print_comebacks(alerts):
    print(f"\n=== FAVOURITE BEHIND ({len(alerts)}) === strong favourites one goal down")
    for r in alerts:
        print(f"{match_line(r['match'])}\n     " + r["text"].replace("\n", "\n     "))

# ---------------------------------------------------------------- run
def scan(records, previous, view=None):
    """-> (reviews, scores by star, favourites behind). A star is 'held' if it was on last time at the same score.
    view: a live_view.View, which knows the prices. Without it only today's watch list and the signals' records count."""
    rows = live_board.scan_once()
    reviews, now_on = [], {}
    for m in rows:
        for text in m["sigs"]:
            key = (m["id"], split_signal(text)[3])
            now_on[key] = (m["H"]["g"], m["A"]["g"])
            reviews.append(review(m, text, records, previous.get(key) == now_on[key], view))
    if view:
        view.add_prices(reviews)
    print_verified(reviews)
    known = [e for m in rows if (e := view.favourite(m))] if view else []       # every match on the board, not only today's list
    behind = comeback.alerts(rows, known + live_board.load_live_watch(), live_board.find_watch_entry)
    if view:
        side = lambda r: "home" if r["team"] == r["match"]["H"]["name"] else "away"
        view.add_prices([{**r, "bet": side(r) + end, "chance": r["chances"][name], "min_odds": comeback.lowest(r["chances"][name]), "key": (r["key"][0], comeback.KEY + end)}
                         for r in behind for end, name in (("-dc", "win or draw"), ("", "win"))])
    print_comebacks(behind)
    live_board.log_new_alerts([{**r["match"], "sigs": [r["signal"]]} for r in behind])   # settled like the stars
    return reviews, now_on, behind

def _view():
    import live_view        # it needs replay.py, which needs this file
    return live_view.View()

def _small():
    """The UAE leagues, which ESPN lacks. It must never stop the board, so a failure here only switches it off."""
    try:
        import small_board      # it needs live_check.py, which needs this file
        small = small_board.SmallBoard()
        small_board.check(small)
        small.settle()
        return small
    except Exception as err:
        print(f"[!] UAE leagues are off this time: {type(err).__name__}: {err}")

def _scan_small(small):
    try:
        return small.scan() if small else []
    except Exception as err:
        print(f"[!] UAE leagues failed this time: {type(err).__name__}: {err}")
        return []

def watch(seconds, verified_only):
    logged = live_board.load_logged_keys()
    logged |= {(i, comeback.KEY) for i, key in logged if key.startswith(comeback.KEY)}
    notifier = Notifier(logged, verified_only)
    previous, failed, warned = {}, 0, False
    view = _view()
    view.refresh()
    small = _small()
    # today's favourites for the CLASS_GAP stars, which used to need cell 2 first
    subprocess.run([sys.executable, str(live_board.APP / "shortlist.py"), "24", "--no-fetch"], capture_output=True)
    while True:
        view.refresh()
        reviews, previous, behind = scan(load_records(), previous, view)
        notifier.update(reviews)
        notifier.update_comebacks(behind)
        notifier.update_small(_scan_small(small))
        if live_board.FAILED:
            print(f"[!] Not reachable this time: {', '.join(sorted(live_board.FAILED))}")
        failed = failed + 1 if len(live_board.FAILED) == len(live_board.LEAGUES) else 0
        if failed >= FAIL_ALERT_AFTER and not warned:
            warned = send("Live board has no data", "Scores can't be reached, so no stars will come until this is fixed.", 4)
        elif warned and not failed:
            send("Live board is back", "Scores are loading again.")
            warned = False
        time.sleep(seconds)

def check_leagues():
    """Count this month's finished matches that carry shots on target in the feed the board reads."""
    span = f"{datetime.now(live_board.IST):%Y%m}"
    for code, slug in LIVE_LEAGUES.items():
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={span}&limit=200"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read().decode("utf-8"))
        except (OSError, ValueError) as err:
            print(f"{code:<5} {slug:<28} not available ({getattr(err, 'code', type(err).__name__)})")
            continue
        done = [e for e in data.get("events", []) if e["status"]["type"].get("completed")]
        stats = sum(any(s.get("name") == "shotsOnTarget" for c in e["competitions"][0]["competitors"]
                        for s in c.get("statistics", [])) for e in done)
        name = (data.get("leagues") or [{}])[0].get("name", "?")
        print(f"{code:<5} {slug:<28} {name:<34} {stats} of {len(done)} matches have shot stats")

def audit():
    """Is the estimated chance honest? Compare it with live results settled since the replay."""
    replay = json.loads(RECORD.read_text(encoding="utf-8"))["signals"]
    records = {k: tuple(v) for k, v in replay.items()}
    groups = {True: [], False: []}
    for r in settled_since_replay():
        if r["outcome"] != "PUSH":
            p = chance(*rate(r), records)
            groups[p >= MIN_CHANCE].append((p, r["outcome"] == "WIN"))
    for high, name in ((True, f"chance {MIN_CHANCE:.0%}+"), (False, "lower chance")):
        x = groups[high]
        if x:
            print(f"{name:<13} {len(x)} decided | expected {sum(p for p, _ in x) / len(x):.0%}, won {sum(w for _, w in x) / len(x):.0%}")
        else:
            print(f"{name:<13} no finished matches yet, check again tomorrow")
    import live_view
    live_view.print_profit(csv.DictReader(SETTLED.open(newline="", encoding="utf-8")) if SETTLED.exists() else [])

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", type=int, metavar="SECONDS", help="keep scanning (60 is a good value)")
    ap.add_argument("--verified-only", action="store_true", help="notify verified stars only")
    ap.add_argument("--test", action="store_true", help="send a test notification")
    ap.add_argument("--check-leagues", action="store_true")
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.test:
        ok = send("Live board test", "Notifications work.", 5)
        raise SystemExit(0 if ok else "Not sent. Set NTFY_TOPIC and check the internet connection.")
    if a.check_leagues:
        return check_leagues()
    if a.audit:
        return audit()
    if not os.environ.get("NTFY_TOPIC"):
        print("[!] NTFY_TOPIC is not set: stars are shown here but not sent to your phone.")
    if not a.watch:
        scan(load_records(), {}, _view())
        return
    try:
        watch(max(a.watch, 20), a.verified_only)
    except KeyboardInterrupt:
        print("\nStopped.")

if __name__ == "__main__":
    main()
