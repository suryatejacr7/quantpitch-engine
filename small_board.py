"""Live alerts for the UAE Pro League and Division 1, which the live board can't see.

  python small_board.py            one look now
  python small_board.py --check    can the scores be read, and how many matches are on today

star_board.py runs this after its own scan, so cell 5 of the notebook covers both. Two alerts:
- FAVOURITE BEHIND: a strong team is one goal down up to minute 70.
- BOTH TO SCORE: one team has scored, the other has not, and the chance that it still does is 70% or more.

Scores come from the UAE FA's own site, free and without a key. It gives no minute, so the clock is worked out from the kickoff.
Always check the score on Dafabet before betting. How strong the teams are comes from our nightly price list, else from this season's results.
The alerts and their results are kept in small_alerts.csv.
"""
import argparse
import csv
import json
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

import comeback
import live_board
import live_check
import live_model

LOG = live_board.APP / "small_alerts.csv"
FIELDS = ["at_ist", "match_id", "league", "kind", "home", "away", "team", "minute", "score", "strength_from", "bet", "chance", "lowest", "also", "ft", "result"]
FAV, BOTH = "FAVOURITE BEHIND", "BOTH TO SCORE"
SURE = 0.70                 # as for the board's verified stars
STRONG_RESULTS = 0.50       # "strong" when we only have results: such estimates stay closer to even than prices do
LAST_BOTH = 75              # later than this one attack decides it
LEG_PRICE = 1.17            # Surya's lowest price for any bet

UAE = "https://www.uaefa.ae/api"
UAE_TIME = timezone(timedelta(hours=4))
UAE_LEAGUES = {"2571": "UAE", "2572": "UAE2"}       # their competition number -> our code. UAE is also the code on the price list


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=12) as r:
        return json.loads(r.read().decode("utf-8"))


def row(match_id, league, minute, clock, names, goals, reds=(0, 0)):
    """A match in the live board's shape, without shots."""
    side = lambda i: {"name": names[i], "full_name": names[i], "g": goals[i], "red": reds[i], "sh": 0, "sot": 0, "crn": 0}
    return {"id": match_id, "lg": league, "min": minute, "clk": clock, "H": side(0), "A": side(1)}


# ---------------------------------------------------------------- UAE FA
def uae_clock(minutes):
    """Minutes since the listed kickoff -> (minute, label). Matches start about a minute late, the second half after about 65."""
    if minutes <= 48:
        m = int(max(0, min(45, minutes - 1)))
        return m, f"about {m}'"
    if minutes < 65:
        return 45, "about half time"
    m = int(min(90, 45 + minutes - 65))
    return m, f"about {m}'"


class Emirates:
    """Live scores and season results of the UAE's top two divisions."""

    def __init__(self, fetch=get):
        self.fetch, self.season, self.season_day = fetch, [], None

    def matches(self, start, end):
        data = self.fetch(f"{UAE}/matches?lang=en&date_from={start:%Y-%m-%d}&date_to={end:%Y-%m-%d}")
        return [m for g in data.get("matches") or [] for m in g["items"] if m["competition_id"] in UAE_LEAGUES]

    def live(self, now):
        """Matches in play. status 3 means playing; finished ones are 4 to 6."""
        out, today = [], now.astimezone(UAE_TIME)
        for m in self.matches(today, today):
            if m.get("status_id") != "3" or "team1_score" not in m:
                continue
            start = datetime.strptime(m["time"], "%Y-%m-%d %I:%M %p").replace(tzinfo=UAE_TIME)
            minute, label = uae_clock((now - start).total_seconds() / 60)
            out.append(row(f"uae:{m['match_id']}", UAE_LEAGUES[m["competition_id"]], minute, label, (m["club1"], m["club2"]),
                           (int(m["team1_score"]), int(m["team2_score"]))))
        return out

    def add_reds(self, m):
        """Red cards are only in the match report, so it is read just before an alert."""
        report = self.fetch(f"{UAE}/match_report?&match_id={m['id'].split(':')[1]}")["match_report"]
        for side, team in (("H", "team1"), ("A", "team2")):
            players = [p for k in ("active", "substitute") for p in as_list((report[team].get(k) or {}).get("player"))]
            m[side]["red"] = sum("rcard" in p for p in players)

    def strength(self, m, now):
        """[home, draw, away, 2.5, over] from this season's league results, or None before each team has played five."""
        today = now.astimezone(UAE_TIME).date()
        if self.season_day != today:
            first = today.replace(year=today.year - (today.month < 7), month=7, day=1)
            self.season = [r for r in self.matches(first, today - timedelta(days=1)) if r.get("status_id") in ("4", "5", "6") and r.get("team1_score")]
            self.season_day = today
        code = next(k for k, v in UAE_LEAGUES.items() if v == m["lg"])
        return from_results([(r["club1"], r["club2"], int(r["team1_score"]), int(r["team2_score"])) for r in self.season if r["competition_id"] == code],
                            m["H"]["name"], m["A"]["name"])


def as_list(x):
    return x if isinstance(x, list) else [x] if x else []


def from_results(played, home, away, usual=8):
    """Chances from goals for and against this season, pulled towards an average team by `usual` matches."""
    if any(sum(t in r[:2] for r in played) < 5 for t in (home, away)):
        return None
    n = len(played)
    avg_h, avg_a = (sum(r[2] for r in played) + 32) / (n + 20), (sum(r[3] for r in played) + 25) / (n + 20)

    def team(t):
        pull = usual * (avg_h + avg_a) / 2
        mine = [(r[2], avg_h, r[3], avg_a) if r[0] == t else (r[3], avg_a, r[2], avg_h) for r in played if t in r[:2]]
        scored, usual_scored, let_in, usual_let_in = (sum(x) for x in zip(*mine))
        return (scored + pull) / (usual_scored + pull), (let_in + pull) / (usual_let_in + pull)
    (att_h, def_h), (att_a, def_a) = team(home), team(away)
    grid = live_model._grid(np.array([avg_h * att_h * def_a]), np.array([avg_a * att_a * def_h]))[0]
    win, lose = float(np.tril(grid, -1).sum()), float(np.triu(grid, 1).sum())
    return [win, 1 - win - lose, lose, 2.5, float(grid[live_model._TOTAL > 2].sum())]


# ---------------------------------------------------------------- alerts
def worth_a_look(m):
    """Can this score give an alert at all?"""
    low, high = sorted((m["H"]["g"], m["A"]["g"]))
    return m["min"] >= live_model.FIRST_MINUTE and (high - low == 1 and m["min"] <= comeback.LAST_MINUTE or low == 0 < high < 4 and m["min"] <= LAST_BOTH)


def alert(m, before, source, model):
    """-> the alert for this match now, or None. before: [home, draw, away, goal line, over] chances from before kickoff."""
    if live_check.no_answer(m, model):
        return None
    side, other, win = ("H", "A", before[0]) if before[0] >= before[2] else ("A", "H", before[2])
    me, them, key = m[side], m[other], "home" if side == "H" else "away"
    share = {b: w / (w + l) for b, (w, l) in live_check.chances(m, before, model).items() if w + l > 1e-6}
    strong = STRONG_RESULTS if source == "results" else comeback.STRONG
    if win >= strong and me["g"] - them["g"] == -1 and me["red"] <= them["red"] and m["min"] <= comeback.LAST_MINUTE:
        kind, team, bets = FAV, me["name"], ["btts"] * (me["g"] == 0) + [f"{key}-dc", f"{key}-dnb", key]
        text = f"{team} was {win:.0%} to win before kickoff and is one behind."
        if source == "list":
            fair = (win, before[2] if side == "H" else before[0], before[4] if before[3] == 2.5 else None)
            text += "\n" + (comeback.RULE if comeback.still_favourite(fair, m["min"]) else comeback.NO_RULE).strip()
    elif 0 in (m["H"]["g"], m["A"]["g"]) and m["H"]["g"] != m["A"]["g"] and m["min"] <= LAST_BOTH and SURE <= share["btts"] <= 1 / LEG_PRICE:
        kind, team, bets = BOTH, (m["H"] if m["H"]["g"] == 0 else m["A"])["name"], ["btts"]
        text = f"{team} still has to score and usually would from here."
    else:
        return None
    need = {b: live_check.lowest(share[b], m["lg"] in model["test"]["leagues"]) for b in bets}
    # The bet to log and lead with: the first that is likely and not too short, else win or draw
    lead = next((b for b in bets if SURE <= share[b] <= 1 / LEG_PRICE), f"{key}-dc" if kind == FAV else "btts")
    name = lambda b: live_check.bet_name(b, m["H"]["name"], m["A"]["name"])
    lines = [f"{name(b)}: chance {share[b]:.0%}, {comeback.two_prices(share[b], need[b])}" for b in [lead, *(b for b in bets if b != lead)] if need[b]]
    told = {"list": "our price list", "results": "this season's results only, a rougher guess"}[source]
    return {"key": (m["id"], kind), "kind": kind, "match": m, "team": team, "bet": lead, "chance": share[lead], "lowest": need[lead],
            "source": source, "also": " | ".join(lines[1:]),
            "text": "\n".join([text, *lines, f"Strength from {told}. Check the score on Dafabet first."])}


class SmallBoard:
    def __init__(self, emirates=None):
        self.emirates = emirates or Emirates()
        self.model, self.seen, self.problems = live_model.load(), {(r["match_id"], r["kind"]) for r in saved()}, []

    def _try(self, name, job, default):
        """A page that can't be read must not stop the board."""
        try:
            return job()
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as err:
            self.problems.append(f"{name} not readable this time ({type(err).__name__})")
        return default

    def scan(self, now=None):
        """-> new and running alerts of this look."""
        now, self.problems = now or datetime.now(timezone.utc), []
        rows = self._try("UAE FA", lambda: self.emirates.live(now), [])
        out = []
        for m in filter(worth_a_look, rows):
            before, source = self.strength(m, now)
            if before and (a := alert(m, before, source, self.model)):
                if a["key"] not in self.seen:
                    self._try("UAE FA report", lambda: self.emirates.add_reds(m), None)
                    a = alert(m, before, source, self.model)
                out += [a] if a else []
        self.show(rows, out)
        for a in out:
            if a["key"] not in self.seen:
                self.seen.add(a["key"])
                save(a)
        return out

    def strength(self, m, now):
        if found := live_check.slate_price(m):
            return found, "list"
        return self._try("UAE FA season", lambda: self.emirates.strength(m, now), None), "results"

    def show(self, rows, alerts):
        print(f"\n=== UAE LEAGUES ({len(rows)} live) ===")
        for m in rows:
            print(f"{m['lg']:<5}{m['clk']:<16}{m['H']['name']} {m['H']['g']}-{m['A']['g']} {m['A']['name']}")
        for a in alerts:
            print(f">>> {a['kind']}\n     " + a["text"].replace("\n", "\n     "))
        for p in self.problems:
            print(f"[!] {p}")

    def settle(self, now=None):
        """Fill in final scores."""
        now, rows = now or datetime.now(timezone.utc), saved()
        old = [r for r in rows if not r["ft"] and now - datetime.fromisoformat(r["at_ist"]) > timedelta(hours=3)]
        final = {}
        if old:
            days = [datetime.fromisoformat(r["at_ist"]).astimezone(UAE_TIME) for r in old]
            for m in self._try("UAE FA", lambda: self.emirates.matches(min(days), max(days)), []):
                if m.get("status_id") in ("4", "5", "6"):
                    final[f"uae:{m['match_id']}"] = int(m["team1_score"]), int(m["team2_score"])
        for r in old:
            if r["match_id"] in final:
                h, a = final[r["match_id"]]
                r["ft"], r["result"] = f"{h}-{a}", f"{float(live_check.outcome(r['bet'], h, a)) + 0.0:g}"
        if final:
            write(rows)
        print(record(rows))


# ---------------------------------------------------------------- the record
def saved():
    if not LOG.exists():
        return []
    with LOG.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(rows):
    tmp = LOG.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LOG)


def save(a):
    m = a["match"]
    write([*saved(), {"at_ist": datetime.now(live_board.IST).isoformat(timespec="seconds"), "match_id": m["id"], "league": m["lg"], "kind": a["kind"],
                      "home": m["H"]["name"], "away": m["A"]["name"], "team": a["team"], "minute": m["min"], "score": f"{m['H']['g']}-{m['A']['g']}",
                      "strength_from": a["source"], "bet": a["bet"], "chance": round(a["chance"], 4), "lowest": a["lowest"] or "", "also": a["also"]}])


def record(rows):
    out = []
    for kind in (FAV, BOTH):
        done = [r for r in rows if r["kind"] == kind and r["result"] not in ("", "0")]
        if done:
            out.append(f"{kind}: {sum(float(r['result']) > 0 for r in done)} of {len(done)} won, expected {sum(float(r['chance']) for r in done) / len(done):.0%}")
    return "UAE leagues so far: " + (" | ".join(out) if out else "no finished alerts yet")


def check(board):
    now = datetime.now(timezone.utc)
    today = now.astimezone(UAE_TIME)
    print(f"UAE: {len(board._try('UAE FA', lambda: board.emirates.matches(today, today), []))} matches today in the top two divisions")
    for p in board.problems:
        print(f"[!] {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    board = SmallBoard()
    if ap.parse_args().check:
        return check(board)
    live_check.refresh_list()
    board.settle()
    board.scan()


if __name__ == "__main__":
    main()
