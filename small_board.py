"""Live alerts for leagues the live board can't see: UAE Division 1, Algeria, Vietnam, Egypt and similar.

  python small_board.py            one look now
  python small_board.py --check    is the key working, what is on today, how many requests are left

star_board.py runs this after its own scan, so cell 5 of the notebook covers both. Two alerts:
- FAVOURITE BEHIND: a strong team is one goal down up to minute 70.
- BOTH TO SCORE: one team has scored, the other has not, and the chance that it still does is 70% or more.

Scores come from two places. The UAE FA site is free and needs no key, but gives no minute, so the clock is worked out from the kickoff.
Every other league needs a free API-Football key (FOOTBALL_API_KEY): 100 requests a day, one account per person. The code spreads them
over the hours with matches, so a score there can be 5 to 15 minutes old. Always check the score on Dafabet before betting.

How strong the teams are comes from our nightly price list, else API-Football's prices from before kickoff, else (UAE) this season's results.
The alerts and their results are kept in small_alerts.csv.
"""
import argparse
import csv
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

import comeback
import live_board
import live_check
import live_model
from core import devig

LOG = live_board.APP / "small_alerts.csv"
USED = live_board.APP / "small_requests.json"       # requests of today, so a restart doesn't start counting again
FIELDS = ["at_ist", "match_id", "league", "kind", "home", "away", "team", "minute", "score", "strength_from", "bet", "chance", "lowest", "also", "ft", "result"]
FAV, BOTH = "FAVOURITE BEHIND", "BOTH TO SCORE"
SURE = 0.70                 # as for the board's verified stars
STRONG_RESULTS = 0.50       # "strong" when we only have results: such estimates stay closer to even than prices do
LAST_BOTH = 75              # later than this one attack decides it
LEG_PRICE = 1.17            # Surya's lowest price for any bet

DAY_LIMIT, KEEP = 100, 4    # requests a day at API-Football, and how many are never used
LOOKUPS = 30                # of these at most this many for prices from before kickoff
FASTEST, SLOWEST = 5, 15    # minutes between two looks
API = "https://v3.football.api-sports.io"
UAE = "https://www.uaefa.ae/api"
UAE_TIME = timezone(timedelta(hours=4))
UAE_LEAGUES = {"2571": "UAE", "2572": "UAE2"}       # their competition number -> our code. UAE is also the code on the price list

# API-Football's country -> (our code, league names wanted or None for all). First ones get their prices looked up first.
# Codes of the price list (THA, IDN, MYS, TKC) are kept, so its Pinnacle prices are found. Leagues ESPN shows live are left to the live board.
COUNTRIES = {
    "Algeria": ("ALG", None), "Vietnam": ("VIE", None), "Egypt": ("EGY", None), "Thailand": ("THA", None), "Indonesia": ("IDN", None),
    "Malaysia": ("MYS", None), "Saudi-Arabia": ("KSA2", r"division 1"), "Turkey": ("TUR2", r"1\. lig"), "Qatar": ("QAT", None),
    "Morocco": ("MAR", None), "Tunisia": ("TUN", None), "Iran": ("IRN", None), "Iraq": ("IRQ", None), "Jordan": ("JOR", None),
    "Kuwait": ("KUW", None), "Bahrain": ("BHR", None), "Oman": ("OMA", None), "Uzbekistan": ("UZB", None), "Singapore": ("SGP", None),
    "Hong-Kong": ("HKG", None), "South-Korea": ("KOR", None), "Israel": ("ISR", None), "Cyprus": ("CYP", None), "Poland": ("POL", None),
    "Czech-Republic": ("CZE", None), "Romania": ("ROU", None), "Bulgaria": ("BUL", None), "Serbia": ("SRB", None),
    "Croatia": ("CRO", None), "Hungary": ("HUN", None), "Slovakia": ("SVK", None), "Slovenia": ("SVN", None), "Ukraine": ("UKR", None),
}
SKIP = re.compile(r"\bu-?\d\d\b|women|reserve|youth|junior|amateur|regional|friendl|\b(3|4|third|fourth)\b.*(liga|league|division)|liga (3|4|iii|iv)\b|\b(iii|iv) liga", re.I)
RANK = {code: i for i, (code, _) in enumerate(COUNTRIES.values())}


def get(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=12) as r:
        return json.loads(r.read().decode("utf-8")), r.headers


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
        data, _ = self.fetch(f"{UAE}/matches?lang=en&date_from={start:%Y-%m-%d}&date_to={end:%Y-%m-%d}")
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
        report = self.fetch(f"{UAE}/match_report?&match_id={m['id'].split(':')[1]}")[0]["match_report"]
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


# ---------------------------------------------------------------- API-Football
class Refused(Exception):
    pass


class ApiFootball:
    """At most DAY_LIMIT requests a day (UTC), spread over the hours in which a match we follow is on."""

    def __init__(self, key, fetch=get):
        self.key, self.fetch = key, fetch
        self.kickoffs, self.planned, self.next_look, self.asked = [], None, None, {}
        try:
            self.used = json.loads(USED.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.used = {}

    def today(self, now):
        day = f"{now.astimezone(timezone.utc):%Y-%m-%d}"
        if self.used.get("day") != day:
            self.used = {"day": day, "all": 0, "lookups": 0}
        return self.used

    def left(self, now):
        return DAY_LIMIT - KEEP - self.today(now)["all"]

    def ask(self, path, now, **params):
        used = self.today(now)
        if self.left(now) <= 0:
            raise Refused("today's 100 free requests are used up")
        used["all"] += 1
        try:
            data, headers = self.fetch(f"{API}/{path}?{urllib.parse.urlencode(params)}", {"x-apisports-key": self.key})
        finally:
            USED.write_text(json.dumps(used), encoding="utf-8")
        if (rest := headers.get("x-ratelimit-requests-remaining")) and rest.isdigit():      # their own count also sees other programs
            used["all"] = max(used["all"], DAY_LIMIT - int(rest))
            USED.write_text(json.dumps(used), encoding="utf-8")
        if data.get("errors"):
            errors = data["errors"]
            raise Refused("; ".join(map(str, errors.values() if isinstance(errors, dict) else errors)))
        return data["response"]

    def plan(self, now):
        """One request a day: when do the matches we follow kick off?"""
        day = self.today(now)["day"]
        if self.planned != day:
            self.kickoffs = [datetime.fromisoformat(f["fixture"]["date"]) for f in self.ask("fixtures", now, date=day) if code_of(f["league"])]
            self.planned = day

    def busy(self, now):
        """Minutes from now on, until midnight UTC, with a match between minute 8 and the 75th (about 95 after kickoff)."""
        end = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        spans, total, last = sorted((max(k + timedelta(minutes=8), now), min(k + timedelta(minutes=95), end)) for k in self.kickoffs), 0, now
        for a, b in spans:
            a = max(a, last)
            if b > a:
                total, last = total + (b - a).total_seconds() / 60, b
        return total

    def on(self, now):
        return any(k + timedelta(minutes=8) <= now <= k + timedelta(minutes=95) for k in self.kickoffs)

    def live(self, now):
        """Matches in play, or None when it is not time to ask yet."""
        if self.next_look and now < self.next_look:
            return None
        self.next_look = now + timedelta(minutes=SLOWEST)       # stands when the request fails, so a wrong key doesn't use up the day
        self.plan(now)
        if not self.on(now):
            self.next_look = now + timedelta(minutes=1)         # costs nothing: only the saved kickoffs are read
            return None
        kept = min(LOOKUPS - self.today(now)["lookups"], self.left(now) // 3)
        wait = min(max(self.busy(now) / max(1, self.left(now) - kept), FASTEST), SLOWEST)
        self.next_look = now + timedelta(minutes=wait)
        return [m for f in self.ask("fixtures", now, live="all") if (m := api_match(f))]

    def strength(self, m, now):
        """[home, draw, away, 2.5, over] from the bookmakers' prices before kickoff, or None. One request per match."""
        if m["id"] in self.asked:
            return self.asked[m["id"]]
        used = self.today(now)
        if used["lookups"] >= LOOKUPS:
            return None
        used["lookups"] += 1
        self.asked[m["id"]] = found = api_prices(self.ask("odds", now, fixture=m["id"].split(":")[1]))
        return found


def code_of(league):
    code, names = COUNTRIES.get(league.get("country"), (None, None))
    name = league.get("name") or ""
    return code if code and not SKIP.search(name) and (not names or re.search(names, name, re.I)) else None


def api_match(f):
    """One API-Football fixture -> a match in play, or None. Extra time and penalties are left out: bets count 90 minutes."""
    status, code = f["fixture"]["status"], code_of(f["league"])
    if not code or status["short"] not in ("1H", "HT", "2H"):
        return None
    minute = 45 if status["short"] == "HT" else int(status.get("elapsed") or 0)
    ids = [f["teams"][s]["id"] for s in ("home", "away")]
    reds = [sum(e.get("type") == "Card" and "Red" in (e.get("detail") or "") and e["team"]["id"] == i for e in f.get("events") or []) for i in ids]
    return row(f"api:{f['fixture']['id']}", code, minute, "HT" if status["short"] == "HT" else f"{minute}'",
               [f["teams"][s]["name"] for s in ("home", "away")], [int(f["goals"][s] or 0) for s in ("home", "away")], reds)


def api_prices(response):
    """Middle chance over all bookmakers, each without its margin."""
    wins, overs = [], []
    for book in (response[0]["bookmakers"] if response else []):
        bets = {b["name"]: {str(v["value"]): float(v["odd"]) for v in b["values"]} for b in book["bets"]}
        x, goals = bets.get("Match Winner", {}), bets.get("Goals Over/Under", {})
        if all(k in x for k in ("Home", "Draw", "Away")) and (p := devig([x[k] for k in ("Home", "Draw", "Away")])) is not None:
            wins.append([float(v) for v in p])
        if "Over 2.5" in goals and "Under 2.5" in goals and (p := devig([goals["Over 2.5"], goals["Under 2.5"]])) is not None:
            overs.append(float(p[0]))
    if not wins:
        return None
    p = np.median(wins, axis=0)
    return [*(float(v) for v in p / p.sum()), 2.5, float(np.median(overs)) if overs else None]


# ---------------------------------------------------------------- alerts
def worth_a_look(m):
    """Can this score give an alert at all? Asked first, because a price can cost a request."""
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
        if source != "results":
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
    lines = [f"{name(b)}: chance {share[b]:.0%}, only at {need[b]:.2f} or higher" for b in [lead, *(b for b in bets if b != lead)] if need[b]]
    told = {"list": "our price list", "prices": "bookmakers before kickoff", "results": "this season's results only, a rougher guess"}[source]
    return {"key": (m["id"], kind), "kind": kind, "match": m, "team": team, "bet": lead, "chance": share[lead], "lowest": need[lead],
            "source": source, "also": " | ".join(lines[1:]),
            "text": "\n".join([text, *lines, f"Strength from {told}. The score can be a few minutes old: check it on Dafabet first."])}


class SmallBoard:
    def __init__(self, key=None, emirates=None, api=None):
        key = key if key is not None else (os.environ.get("FOOTBALL_API_KEY") or "").strip()
        self.emirates = emirates or Emirates()
        self.api = api or (ApiFootball(key) if key else None)
        self.model, self.seen, self.problems = live_model.load(), {(r["match_id"], r["kind"]) for r in saved()}, []

    def _try(self, name, job, default):
        """One source that fails must not stop the other, or the live board."""
        try:
            return job()
        except Refused as err:
            self.problems.append(f"{name}: {err}")
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as err:
            self.problems.append(f"{name} not readable this time ({type(err).__name__})")
        return default

    def scan(self, now=None):
        """-> new and running alerts of this look."""
        now, self.problems = now or datetime.now(timezone.utc), []
        rows = self._try("UAE FA", lambda: self.emirates.live(now), [])
        rows += (self._try("API-Football", lambda: self.api.live(now), None) or []) if self.api else []
        rows.sort(key=lambda m: (RANK.get(m["lg"], -1), m["min"]))
        out = []
        for m in filter(worth_a_look, rows):
            before, source = self.strength(m, now)
            if before and (a := alert(m, before, source, self.model)):
                if m["id"].startswith("uae:") and a["key"] not in self.seen:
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
        if m["id"].startswith("uae:"):
            return self._try("UAE FA season", lambda: self.emirates.strength(m, now), None), "results"
        return self._try("API-Football prices", lambda: self.api.strength(m, now), None), "prices"

    def show(self, rows, alerts):
        print(f"\n=== SMALLER LEAGUES ({len(rows)} live) ===" + ("" if self.api else " UAE only: no FOOTBALL_API_KEY in Colab Secrets"))
        for m in rows:
            print(f"{m['lg']:<5}{m['clk']:<16}{m['H']['name']} {m['H']['g']}-{m['A']['g']} {m['A']['name']}")
        for a in alerts:
            print(f">>> {a['kind']}\n     " + a["text"].replace("\n", "\n     "))
        for p in self.problems:
            print(f"[!] {p}")

    def settle(self, now=None):
        """Fill in final scores: UAE for free, the others with one request per 20 matches."""
        now, rows = now or datetime.now(timezone.utc), saved()
        old = [r for r in rows if not r["ft"] and now - datetime.fromisoformat(r["at_ist"]) > timedelta(hours=3)]
        final, uae = {}, [r for r in old if r["match_id"].startswith("uae:")]
        if uae:
            days = [datetime.fromisoformat(r["at_ist"]).astimezone(UAE_TIME) for r in uae]
            for m in self._try("UAE FA", lambda: self.emirates.matches(min(days), max(days)), []):
                if m.get("status_id") in ("4", "5", "6"):
                    final[f"uae:{m['match_id']}"] = int(m["team1_score"]), int(m["team2_score"])
        ids = sorted({r["match_id"].split(":")[1] for r in old if r["match_id"].startswith("api:")})[:20]
        if ids and self.api:
            for f in self._try("API-Football", lambda: self.api.ask("fixtures", now, ids="-".join(ids)), []):
                full = f["score"]["fulltime"]           # 90 minutes, without extra time
                if f["fixture"]["status"]["short"] in ("FT", "AET", "PEN") and full["home"] is not None:
                    final[f"api:{f['fixture']['id']}"] = full["home"], full["away"]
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
    return "Smaller leagues so far: " + (" | ".join(out) if out else "no finished alerts yet")


def check(board):
    now = datetime.now(timezone.utc)
    today = now.astimezone(UAE_TIME)
    print(f"UAE: {len(board._try('UAE FA', lambda: board.emirates.matches(today, today), []))} matches today in the top two divisions")
    if not board.api:
        print("API-Football: no FOOTBALL_API_KEY, so only the UAE is covered")
    elif board._try("API-Football", lambda: board.api.plan(now) or True, False):
        times = sorted(k.astimezone(live_board.IST) for k in board.api.kickoffs)
        print(f"API-Football: key works, {len(times)} matches today" + (f" from {times[0]:%H:%M} to {times[-1]:%H:%M} IST" if times else "")
              + f", {board.api.left(now)} requests left until 05:30 IST")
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
