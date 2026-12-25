"""Football model: win, draw and loss chances from results and shots only. No bookmaker price goes in.

  python football.py chances "Al Nassr" "Al Hilal"     one match (--neutral for neutral ground, --league KSA for a shared name)
  python football.py test                              learn on older matches, score on newer ones, against the prices before kickoff
  python football.py train                             learn on everything and write football.json

Every team has one set of ratings, updated after each match in any competition ESPN covers, so cup ties between leagues work.
football_ratings.json holds the ratings at the last training, so a normal run only reads the matches since then.
Results are kept in cache/results, one file a month; only the last two months are read again. Prices are used in the test and for
the silent warning, never for the chances. The bookmaker is still the better forecaster: see football.json, "test".
"""
import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
from scipy.optimize import minimize

from core import CACHE, HERE, LIVE_LEAGUES, score_90
from paper import _load_aliases, norm
from replay import API, get

WEIGHTS = HERE / "football.json"
RATINGS = HERE / "football_ratings.json"     # every team at the last training
STORE = CACHE / "results"
NEW = 3                                 # a team's first match moves its ratings 1 + NEW times as far, fading out over about 15 matches
START = (2023, 7)                       # first month read
SPLIT = "2025-07-01"                    # the test learns before this day and is scored after it
WARM = 8                                # matches a team needs before its ratings count
GAP = 0.10                              # this much keener than the bookmaker is a warning
L2 = 20
WOMEN = {"WSL", "AUSW"}
CUPS = {"UCL", "UEL", "UECL", "EFL", "CDR", "CIT", "KSC", "ACL", "ACL2", "BRC", "LIB", "SUD", "FAC", "DFB", "ASC"}
ELSEWHERE = {"SSC": "ksa", "TKC": "tur", "JEC": "jpn", "UAE": "uae", "THA": "tha", "MYS": "mys", "IDN": "idn"}      # leagues and cups ESPN lacks
CONTINENTS = {"uefa", "afc", "conmebol"}
USUAL = (1.5, 1.2, 4.8, 4.0)            # goals and shots on target, home and away, before a competition has its own figures
SIDE = ("home", "ground", "elo", "goals", "shots")      # move home against away; ground: the league's own home edge. Last-six form, shots and rest days added nothing on top
DRAW = ("one", "close", "open")                                            # move the draw


# ---------------------------------------------------------------- results
def months(today=None):
    today = today or date.today()
    y, m = START
    while (y, m) <= (today.year, today.month):
        yield f"{y}{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def parse(code, e):
    """One finished ESPN event as a flat dict with the 90-minute score, or None."""
    comp = e["competitions"][0]
    score = score_90(comp)
    side = {c["homeAway"]: c for c in comp["competitors"]}
    if score is None or len(side) != 2:
        return None
    out = {"id": e["id"], "lg": code, "date": e["date"], "neutral": bool(comp.get("neutralSite")), "hg": score[0], "ag": score[1]}
    for k, c in side.items():
        found = {s["name"]: s.get("displayValue") for s in c.get("statistics") or []}
        try:
            on = float(found["shotsOnTarget"]) if float(found["totalShots"]) else None      # no shots at all: ESPN had no figures
        except (KeyError, TypeError, ValueError):
            on = None
        out[k] = {"id": str(c["team"]["id"]), "name": c["team"]["displayName"], "on": on}
    return out


def month_results(code, month, fresh):
    f = STORE / f"{code}_{month}.json"
    if f.exists() and not fresh:
        return json.loads(f.read_text(encoding="utf-8"))
    body = get(f"{API}/{LIVE_LEAGUES[code]}/scoreboard?dates={month}&limit=400")
    if "events" not in body:            # keep what we had; ask again next time
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    rows = [r for e in body["events"] if e["status"]["type"].get("completed") and (r := parse(code, e))]
    f.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def results(since=""):
    """Every finished match from this moment (default: START), oldest first."""
    STORE.mkdir(parents=True, exist_ok=True)
    every = [m for m in months() if m >= since[:7].replace("-", "")]
    jobs = [(c, m, m in every[-2:]) for c in LIVE_LEAGUES for m in every]
    with ThreadPoolExecutor(16) as pool:
        rows = [r for part in pool.map(lambda j: month_results(*j), jobs) for r in part]
    return sorted({r["id"]: r for r in rows if r["date"] >= since}.values(), key=lambda r: (r["date"], r["id"]))


# ---------------------------------------------------------------- ratings
class Ratings:
    """Elo, scoring and shooting strength of every team. look() before the match, add() after it."""

    def __init__(self):
        self.team, self.name, self.where = {}, {}, {}
        self.level = {}                 # competition -> usual goals and shots on target (home, away)

    def save(self, until):
        """Ratings after every match before `until`, so later runs only read the matches since then."""
        short = lambda t: {k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()}
        RATINGS.write_text(json.dumps({"until": until, "level": self.level, "name": self.name, "where": self.where,
                                       "team": {k: short(t) for k, t in self.team.items()}}, separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls):
        """(saved ratings, the moment they run up to)."""
        x, r = json.loads(RATINGS.read_text(encoding="utf-8")), cls()
        r.team, r.name, r.where, r.level = x["team"], x["name"], x["where"], {k: tuple(v) for k, v in x["level"].items()}
        return r, x["until"]

    def _team(self, t, code):
        if t not in self.team:
            peers = [self.team[p]["elo"] for p, c in self.where.items() if c == code]
            self.team[t] = {"elo": float(np.mean(peers)) - 30 if len(peers) >= 8 else 1500.0, "att": 0.0, "dfn": 0.0,
                            "s_att": 0.0, "s_dfn": 0.0, "n": 0}
        return self.team[t]

    def look(self, code, home, away, neutral=False):
        """The model's inputs for a match."""
        h, a = self._team(home, code), self._team(away, code)
        hg, ag = self.level.get(code, USUAL)[:2]
        return {"home": 0.0 if neutral else 1.0, "ground": 0.0 if neutral else math.log(hg / ag) - math.log(USUAL[0] / USUAL[1]), "elo": (h["elo"] - a["elo"]) / 100,
                "goals": h["att"] - h["dfn"] - a["att"] + a["dfn"],      # dfn: above 0 concedes more than usual
                "shots": h["s_att"] - h["s_dfn"] - a["s_att"] + a["s_dfn"], "one": 1.0, "close": abs(h["elo"] - a["elo"]) / 100,
                "open": h["att"] + h["dfn"] + a["att"] + a["dfn"] + math.log((hg + ag) / 2.7),
                "n": min(h["n"], a["n"])}

    def add(self, m):
        code, hid, aid = m["lg"], m["home"]["id"], m["away"]["id"]
        h, a = self._team(hid, code), self._team(aid, code)
        if m["lg"] not in CUPS:
            self.where[hid] = self.where[aid] = code
        self.name[hid], self.name[aid] = m["home"]["name"], m["away"]["name"]
        lv = list(self.level.setdefault(code, USUAL))
        mid = (lv[0] + lv[1]) / 2
        base = (mid, mid) if m["neutral"] else lv[:2]
        gd = m["hg"] - m["ag"]
        expected = 1 / (1 + 10 ** (-(h["elo"] - a["elo"] + (0 if m["neutral"] else 65)) / 400))
        fast = [1 + NEW / (1 + t["n"] / 5) for t in (h, a)]      # little is known about a new team, so it learns faster
        both = min(fast)
        step = 20 * (1 if not gd else math.log2(1 + abs(gd))) * ((gd > 0) + 0.5 * (gd == 0) - expected)
        h["elo"] += step * fast[0]
        a["elo"] -= step * fast[1]
        for me, them, scored, usual in ((h, a, m["hg"], base[0]), (a, h, m["ag"], base[1])):
            miss = both * 0.035 * (scored - usual * math.exp(me["att"] + them["dfn"]))
            me["att"], them["dfn"] = me["att"] + miss, them["dfn"] + miss
        h["n"], a["n"] = h["n"] + 1, a["n"] + 1
        hs, as_ = m["home"]["on"], m["away"]["on"]
        if hs is not None and as_ is not None:
            for me, them, on, usual in ((h, a, hs, lv[2]), (a, h, as_, lv[3])):
                miss = both * 0.013 * (on - usual * math.exp(me["s_att"] + them["s_dfn"]))
                me["s_att"], them["s_dfn"] = me["s_att"] + miss, them["s_dfn"] + miss
            lv[2], lv[3] = lv[2] + 0.005 * (hs - lv[2]), lv[3] + 0.005 * (as_ - lv[3])
        if not m["neutral"]:
            lv[0], lv[1] = lv[0] + 0.005 * (m["hg"] - lv[0]), lv[1] + 0.005 * (m["ag"] - lv[1])
        self.level[code] = tuple(lv)


def replay_all(rows, start=None):
    """(inputs before every match, the ratings after the last one). start: ratings to carry on from."""
    r, out = start or Ratings(), []
    for m in rows:
        out.append(r.look(m["lg"], m["home"]["id"], m["away"]["id"], m["neutral"]))
        r.add(m)
    return out, r


# ---------------------------------------------------------------- chances
def _matrix(looks):
    return np.array([[x[k] for k in SIDE] for x in looks]), np.array([[x[k] for k in DRAW] for x in looks])


def _chances(w, side, draw):
    s, d = side @ w[:len(SIDE)], draw @ w[len(SIDE):]
    z = np.c_[s, d, -s]
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit(looks, y):
    side, draw = _matrix(looks)
    hit = np.eye(3)[y]

    def loss(w):
        p = _chances(w, side, draw)
        g = p - hit
        return (-np.log(p[np.arange(len(y)), y]).sum() + L2 * w @ w) / len(y), \
            (np.r_[side.T @ (g[:, 0] - g[:, 2]), draw.T @ g[:, 1]] + 2 * L2 * w) / len(y)
    return minimize(loss, np.zeros(len(SIDE) + len(DRAW)), jac=True, method="L-BFGS-B").x


def weights():
    x = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    return np.array([x["side"][k] for k in SIDE] + [x["draw"][k] for k in DRAW])


def _country(code):
    return ELSEWHERE.get(code) or LIVE_LEAGUES.get(code, "").split(".")[0]


# Dafabet and Pinnacle names -> ESPN's name for the same club, where teams.json doesn't already join them.
SAME = {norm(k): v for k, v in {
    "Newcastle United Jets": "Newcastle Jets",
    "Charleroi": "Royal Charleroi SC", "Genk": "Racing Genk", "Gent": "KAA Gent", "Leuven": "OH Leuven", "Royal Antwerp": "Antwerp",
    "SK Beveren": "Waasland-Beveren", "SV Zulte-Waregem": "Zulte-Waregem", "Sint Truiden": "Sint-Truidense",
    "Union Saint-Gilloise": "Union St.-Gilloise", "Westerlo": "KVC Westerlo",
    "CD Castellón": "Castellón", "CD Mirandés": "Mirandés", "Zaragoza": "Real Zaragoza",
    "Braunschweig": "TSV Eintracht Braunschweig", "Heidenheim": "1. FC Heidenheim 1846",
    "Hiroshima Sanfrecce FC": "Sanfrecce Hiroshima", "JEF United Chiba": "JEF United Ichihara-Chiba",
    "Kyoto Purple Sanga": "Kyoto Sanga", "Tokyo Verdy": "Tokyo Verdy 1969",
    "Abha Club": "Abha", "Al-Faisaly KSA FC": "Al Faisaly", "Falkirk F.C.": "Falkirk", "Hearts": "Heart of Midlothian",
}.items()}

def _plain(name):
    """One spelling for a club: teams.json knows the bookmakers' and football-data's names."""
    return norm(_load_aliases().get(norm(name), name))


class Model:
    """Ready to use: the saved ratings, brought up to date, and the saved weights."""

    def __init__(self):
        start, until = Ratings.load()
        self.ratings = replay_all(results(until), start)[1]
        self.w = weights()
        self.names = defaultdict(list)
        for t, name in self.ratings.name.items():
            self.names[_plain(name)].append(t)

    def find(self, name, code=""):
        """Team id for an exact or known name, or None. The league settles names that several clubs share, such as Al Ahli."""
        home = lambda t: self.ratings.where.get(t)          # the club's own league, None when ESPN only has it in cups
        ids = [t for t in self.names.get(_plain(name), ()) or self.names.get(_plain(SAME.get(norm(name), name)), ()) if (home(t) in WOMEN) == (code in WOMEN)]
        land = _country(code)
        if land and land not in CONTINENTS:
            ids = [t for t in ids if _country(home(t)) in (land, "")]
            ids = [t for t in ids if home(t)] or ids
        if len(ids) > 1:
            ids = [t for t in ids if code and home(t) == code]
        return ids[0] if len(ids) == 1 else None

    def chances(self, home, away, code="", neutral=False):
        """[home, draw, away] for two team ids, or None when a team has too few matches."""
        if not all(t in self.ratings.team for t in (home, away)):
            return None
        x = self.ratings.look(code or self.ratings.where.get(home, ""), home, away, neutral)
        return None if x["n"] < WARM else [float(v) for v in _chances(self.w, *_matrix([x]))[0]]


def warning(ours, prices):
    """0 or 2 for the side the football model likes GAP more than the bookmaker does, else None. Prices without margin."""
    gaps = {i: ours[i] - prices[i] for i in (0, 2)}
    side = max(gaps, key=gaps.get)
    return side if gaps[side] >= GAP else None


# ---------------------------------------------------------------- test
def prices(ids):
    """{match id: fair (home, draw, away)} from the file live_train.py collects."""
    from live_train import FILE, before_kickoff
    out = {}
    with FILE.open(encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m["id"] in ids and (p := before_kickoff(m["odds"])):
                out[m["id"]] = p[:3]
    return out


def report(rows, looks):
    y = np.array([0 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 2 for m in rows])
    day, ready = np.array([m["date"][:10] for m in rows]), np.array([x["n"] >= WARM for x in looks])
    old, new = (day < SPLIT) & ready, (day >= SPLIT) & ready
    w = fit([x for x, k in zip(looks, old) if k], y[old])
    p = _chances(w, *_matrix(looks))
    book = prices({m["id"] for m, k in zip(rows, new) if k})
    k = np.array([i for i in np.where(new)[0] if rows[i]["id"] in book])
    q, y2, ours = np.array([book[rows[i]["id"]] for i in k]), y[k], p[k]
    loss = lambda c: round(float(-np.log(c[np.arange(len(k)), y2]).mean()), 4)
    right = lambda c: round(100 * float((c.argmax(1) == y2).mean()), 1)
    out = {"learned_on": int(old.sum()), "tested_on": len(k), "from": SPLIT, "log_loss": {"football": loss(ours), "bookmaker": loss(q)},
           "top_pick_right_pct": {"football": right(ours), "bookmaker": right(q)}, "said_happened_n": {}, "leagues": {}}
    flat = np.concatenate([ours[:, 0], ours[:, 2]]), np.concatenate([y2 == 0, y2 == 2])
    for lo in np.arange(0.1, 0.9, 0.1):
        b = (flat[0] >= lo) & (flat[0] < lo + 0.1)
        if b.sum() >= 50:
            out["said_happened_n"][f"{lo:.0%}-{lo + 0.1:.0%}"] = [round(float(flat[0][b].mean()), 3), round(float(flat[1][b].mean()), 3), int(b.sum())]
    a, b = np.c_[ours[:, 0], ours[:, 2]], np.c_[q[:, 0], q[:, 2]]
    keen, won = a - b >= GAP, np.c_[y2 == 0, y2 == 2]
    out["keener_than_bookmaker"] = {"cases": int(keen.sum()), "football_said": round(float(a[keen].mean()), 3),
                                    "bookmaker_said": round(float(b[keen].mean()), 3), "won": round(float(won[keen].mean()), 3)}
    by = defaultdict(list)
    for j, i in enumerate(k):
        by[rows[i]["lg"]].append(j)
    for lg, js in sorted(by.items()):
        if len(js) >= 100:
            c, r = ours[js], y2[js]
            out["leagues"][lg] = [len(js), right_of(c, r), right_of(q[js], r)]
    return out


def right_of(c, y):
    return round(100 * float((c.argmax(1) == y).mean()), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["chances", "test", "train"])
    ap.add_argument("teams", nargs="*")
    ap.add_argument("--league", default="")
    ap.add_argument("--neutral", action="store_true")
    a = ap.parse_args()
    if a.command == "chances":
        if len(a.teams) != 2:
            raise SystemExit("Give two team names.")
        model, code = Model(), a.league.upper()
        ids = [model.find(t, code) for t in a.teams]
        if None in ids:
            raise SystemExit(f"Not found, or more than one club has this name: {a.teams[ids.index(None)]}. Use ESPN's full name or --league.")
        p = model.chances(*ids, code, a.neutral)
        return print("Too few matches to rate." if p is None else
                     f"Football model: {a.teams[0]} {p[0]:.0%}, draw {p[1]:.0%}, {a.teams[1]} {p[2]:.0%}")
    rows = results()
    looks, _ = replay_all(rows)
    test = report(rows, looks)
    print(json.dumps(test, indent=1))
    if a.command == "train":
        ready = [i for i, x in enumerate(looks) if x["n"] >= WARM]
        y = np.array([0 if rows[i]["hg"] > rows[i]["ag"] else 1 if rows[i]["hg"] == rows[i]["ag"] else 2 for i in ready])
        w = fit([looks[i] for i in ready], y)
        WEIGHTS.write_text(json.dumps({"made": str(date.today()), "matches": len(ready), "side": dict(zip(SIDE, w.round(4).tolist())),
                                       "draw": dict(zip(DRAW, w[len(SIDE):].round(4).tolist())), "test": test}, indent=1) + "\n", encoding="utf-8")
        until = f"{date.today() - timedelta(days=2)}T00:00Z"      # matches of the last two days may still be missing
        replay_all([m for m in rows if m["date"] < until])[1].save(until)
        print(f"Learned from {len(ready)} matches.")


if __name__ == "__main__":
    main()
