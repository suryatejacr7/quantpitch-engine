"""Learn and test live_model.py on finished matches. Uses free ESPN data only.

  python live_train.py collect 202307 202612     about 45,000 matches into cache/live_matches.jsonl (15 minutes)
  python live_train.py fit                       test on the newest matches, then write live_model.json

Each match has the minute of every goal, red card, shot and corner, and the bookmakers' prices before kickoff.
The test learns on matches before SPLIT and is scored on the later ones. The saved weights then use every match.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

import live_model as lm
from core import CACHE, LIVE_LEAGUES, devig
from replay import API, ON_TARGET, SHOT, get

FILE = CACHE / "live_matches.jsonl"
SPLIT = "2025-07-01"
MINUTES = np.arange(5, 90, 5)
TEAM = ("g", "red", "sh", "sot", "crn")
MIN_TESTED = 100        # held-out matches a league needs before its record counts as tested

# ---------------------------------------------------------------- collect
def decimal(american):
    try:
        v = float(american)
    except (TypeError, ValueError):
        return None
    return None if abs(v) < 100 else 1 + v / 100 if v > 0 else 1 + 100 / -v

def before_kickoff(odds):
    """ESPN's bookmaker list -> [home, draw, away, goal line, over] without margin, or None. Medians over bookmakers."""
    wins, overs = [], defaultdict(list)
    for name, h, d, a, line, over, under in odds:
        if "live" in name.lower() or name == "Bet 365":     # these two change during the match
            continue
        x = [decimal(v) for v in (h, d, a)]
        if all(x) and 1 < sum(1 / v for v in x) < 1.2:
            wins.append(devig(x))
        x = [decimal(v) for v in (over, under)]
        if line in (1.5, 2.5, 3.5, 4.5) and all(x) and 1 < sum(1 / v for v in x) < 1.15:
            p = devig(x)
            if 0.2 < p[0] < 0.8:        # further out it is a price taken during the match
                overs[line].append(p[0])
    if not wins:
        return None
    p = np.median(wins, axis=0)
    line = max(overs, key=lambda k: len(overs[k])) if overs else None
    return [*(float(v) for v in p / p.sum()), line, float(np.median(overs[line])) if overs else None]

def odds_rows(summary):
    side = lambda o, k: (o.get(k) or {}).get("moneyLine")
    return [[o["provider"]["name"], side(o, "homeTeamOdds"), side(o, "drawOdds"), side(o, "awayTeamOdds"),
             o.get("overUnder"), o.get("overOdds"), o.get("underOdds")] for o in summary.get("odds") or []]

def finished(item):
    code, month = item
    events = get(f"{API}/{LIVE_LEAGUES[code]}/scoreboard?dates={month}&limit=300").get("events", [])
    return [(code, e) for e in events if e["status"]["type"].get("name") in ("STATUS_FULL_TIME", "STATUS_FINAL")]

def load(item):
    code, e = item
    try:
        s = get(f"{API}/{LIVE_LEAGUES[code]}/summary?event={e['id']}")
        comp = e["competitions"][0]
        side = {c["homeAway"]: c for c in comp["competitors"]}
        return {"id": e["id"], "lg": code, "date": e["date"],
                "names": {k: c["team"]["displayName"] for k, c in side.items()},
                "tid": {k: str(c["team"]["id"]) for k, c in side.items()},
                "ft": {k: int(c["score"]) for k, c in side.items()},
                "stats": {k: {q["name"]: q.get("displayValue") for q in c.get("statistics", [])} for k, c in side.items()},
                "details": [[d["clock"].get("displayValue"), d["type"].get("text"), str((d.get("team") or {}).get("id")),
                             d.get("ownGoal"), d.get("redCard"), d.get("scoringPlay"), d.get("shootout")]
                            for d in comp.get("details") or []],
                "odds": odds_rows(s),
                "events": [[c["time"].get("displayValue"), c["play"]["type"].get("type", ""), (c["play"].get("team") or {}).get("displayName")]
                           for c in s.get("commentary", []) if c.get("play")]}
    except (KeyError, TypeError, ValueError, IndexError):
        return None

def collect(first, last):
    months = [f"{y}{m:02d}" for y in range(int(first[:4]), int(last[:4]) + 1) for m in range(1, 13) if first <= f"{y}{m:02d}" <= last]
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(16) as pool, FILE.open("w", encoding="utf-8") as f:
        found = [x for part in pool.map(finished, [(c, m) for c in LIVE_LEAGUES for m in months]) for x in part]
        print(f"{len(found)} matches to read")
        for m in pool.map(load, found):
            if m:
                f.write(json.dumps(m) + "\n")

# ---------------------------------------------------------------- one match -> state at each minute
def minute_of(clock):
    m = re.match(r"\d+", clock or "")
    return int(m[0]) if m else None

def goals_and_reds(m):
    """[(minute, side)] twice, or None when the goals don't add up to the final score."""
    side_of = {v: k for k, v in m["tid"].items()}
    flip = {"home": "away", "away": "home"}
    for own_goal_to_opponent in (False, True):       # the feed is not consistent about who owns an own goal
        goals, reds = [], []
        for clock, _, team, own, red, scored, shootout in m["details"]:
            side, minute = side_of.get(team), minute_of(clock)
            if side is None or minute is None or shootout:
                continue
            if red:
                reds.append((minute, side))
            if scored:
                goals.append((minute, flip[side] if own and own_goal_to_opponent else side))
        if Counter(s for _, s in goals) == Counter({k: v for k, v in m["ft"].items() if v}):
            return goals, reds
    return None

def shots(m):
    """[(minute, side, 'sot' | 'sh' | 'crn')], or None when they disagree with the final stats."""
    side_of = {v: k for k, v in m["names"].items()}
    out = []
    for clock, kind, team in m["events"]:
        side, minute = side_of.get(team), minute_of(clock)
        what = "sot" if kind in ON_TARGET else "sh" if kind in SHOT else "crn" if kind == "corner-awarded" else None
        if side and minute is not None and what:
            out.append((minute, side, what))
    count = lambda side, *kinds: sum(s == side and k in kinds for _, s, k in out)
    try:
        good = all(abs(count(k, "sot") - float(m["stats"][k]["shotsOnTarget"])) <= 1
                   and abs(count(k, "sot", "sh") - float(m["stats"][k]["totalShots"])) <= 3 for k in side_of.values())
    except (KeyError, TypeError, ValueError):
        return None
    return out if good and any(k != "crn" for *_, k in out) else None

def states(goals, reds, shot_list):
    """minutes x (home, away) x TEAM, as the live feed would have shown them."""
    out = np.zeros((len(MINUTES), 2, len(TEAM)))
    rows = [(t, s, ("g",)) for t, s in goals] + [(t, s, ("red",)) for t, s in reds]
    rows += [(t, s, ("sh", "sot") if k == "sot" else (k,)) for t, s, k in shot_list or []]
    for t, side, keys in rows:
        for k in keys:
            out[MINUTES >= t, ("home", "away").index(side), TEAM.index(k)] += 1
    return out

class Data:
    def __init__(self, lines):
        rows = []
        for line in lines:
            m = json.loads(line)
            found, price = goals_and_reds(m), before_kickoff(m["odds"])
            if found and price:
                s = shots(m)
                rows.append((m["lg"], m["date"][:10], [np.nan if v is None else v for v in price], [m["ft"]["home"], m["ft"]["away"]],
                             s is not None, states(*found, s), [min(t, 90) for t, _ in found[0]]))
        lg, day, price, final, has, state, self.goal_minutes = zip(*rows)
        self.league, self.day, self.has_shots = np.array(lg), np.array(day), np.array(has)
        self.final, self.state = np.array(final), np.array(state)
        p = np.array(price, float)
        self.rate_h, self.rate_a = lm.rates(p[:, 0], p[:, 2], p[:, 4], p[:, 3])

    def at(self, k, i):
        """Both teams' numbers of matches k at MINUTES[i]."""
        return [dict(zip(TEAM, self.state[k, i, s].T)) for s in (0, 1)]

# ---------------------------------------------------------------- fit and test
def design(data, k, left):
    x, y, offset = [], [], []
    for i, t in enumerate(MINUTES):
        home, away = data.at(k, i)
        for is_home, r, o, me, them in ((1, data.rate_h[k], data.rate_a[k], home, away), (0, data.rate_a[k], data.rate_h[k], away, home)):
            x.append(lm.features(t, is_home, r, o, me, them, 1 - left[t]))
            y.append(data.final[k, 1 - is_home] - me["g"])
            offset.append(np.full(len(k), np.log(left[t])))
    return np.concatenate(x), np.concatenate(y), np.concatenate(offset)

def poisson_fit(x, y, offset, pull=20.0):
    """Poisson regression, pulled towards 'the pre-match rate is right'."""
    start = np.zeros(x.shape[1])
    start[lm.FEATURES.index("own rate")] = 1
    w = start.copy()
    for _ in range(30):
        mu = np.exp(offset + x @ w)
        step = np.linalg.solve((x * mu[:, None]).T @ x + pull * np.eye(len(w)), x.T @ (y - mu) - pull * (w - start))
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return w

def fit(data, use):
    """use: which matches to learn from."""
    minutes = np.concatenate([data.goal_minutes[i] for i in np.where(use)[0]])
    left = np.array([(minutes > t).mean() for t in range(90)] + [0.02])
    everyone, with_shots = np.where(use)[0], np.where(use & data.has_shots)[0]
    x, y, offset = design(data, everyone, left)
    model = {"left": left.round(4).tolist(), "draw": 0.0,
             "score only": poisson_fit(x[:, :lm.SCORE_ONLY], y, offset).round(4).tolist(),
             "shots": poisson_fit(*design(data, with_shots, left)).round(4).tolist()}
    level = data.final[everyone, 0] == data.final[everyone, 1]
    def loss(draw):
        total = 0
        for i in range(0, len(MINUTES), 4):
            m, h, a = lm.finals({**model, "draw": draw}, np.full(len(everyone), MINUTES[i]), data.rate_h[everyone],
                                data.rate_a[everyone], *data.at(everyone, i), shots=False)
            total += log_loss((m * (h == a)).sum((1, 2)), level)
        return total
    model["draw"] = float(min(np.arange(0, 0.41, 0.02), key=loss).round(2))
    return model

def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.where(y, np.log(p), np.log(1 - p)).mean())

MARKETS = {"win": lambda h, a, hs, as_: h > a, "win ": lambda h, a, hs, as_: a > h,         # home and away, counted as one
           "win or draw": lambda h, a, hs, as_: h >= a, "win or draw ": lambda h, a, hs, as_: a >= h,
           "both score": lambda h, a, hs, as_: (h > 0) & (a > 0),
           "one more goal": lambda h, a, hs, as_: h + a > hs + as_, "two more goals": lambda h, a, hs, as_: h + a > hs + as_ + 1}

def predictions(data, k, model, shots):
    """market -> (chance, happened, minute) for every open bet of matches k."""
    out = defaultdict(list)
    for i, t in enumerate(MINUTES):
        home, away = data.at(k, i)
        m, h, a = lm.finals(model, np.full(len(k), t), data.rate_h[k], data.rate_a[k], home, away, shots)
        wide = lambda v: v[:, None, None]
        for name, rule in MARKETS.items():
            p = (m * rule(h, a, wide(home["g"]), wide(away["g"]))).sum((1, 2))
            happened = rule(data.final[k, 0], data.final[k, 1], home["g"], away["g"])
            open_ = p < 0.999
            out[name.strip()].append(np.stack([p[open_], happened[open_], np.full(open_.sum(), t)]))
    return {name: np.concatenate(v, axis=1) for name, v in out.items()}

def report(data):
    early, late = data.day < SPLIT, data.day >= SPLIT
    model = fit(data, early)
    plain = {**model, "draw": 0.0, "score only": [0, 0, 1]}         # the old way: price before kickoff and time only
    out = {"learned_on": int(early.sum()), "tested_on": int(late.sum()), "tested_from": SPLIT, "through": max(data.day), "markets": {}}
    parts = [(np.where(late & (data.has_shots == s))[0], s) for s in (True, False)]
    new = [predictions(data, k, model, s) for k, s in parts]
    old = [predictions(data, k, plain, False) for k, s in parts]
    no_shots = [predictions(data, k, model, False) for k, s in parts]
    for name in new[0]:
        p, y, t = np.concatenate([x[name] for x in new], axis=1)
        q, z = np.concatenate([x[name] for x in old], axis=1)[:2]
        u, v = np.concatenate([x[name] for x in no_shots], axis=1)[:2]
        bands = {}
        for lo in np.arange(0.1, 0.9, 0.1):
            b = (p >= lo) & (p < lo + 0.1)
            bands[f"{lo:.0%}-{lo + 0.1:.0%}"] = [round(float(p[b].mean()), 3), round(float(y[b].mean()), 3), int(b.sum())]
        out["markets"][name] = {"log_loss": round(log_loss(p, y == 1), 4), "score_only": round(log_loss(u, v == 1), 4),
                                "price_and_time_only": round(log_loss(q, z == 1), 4), "said_happened_n": bands,
                                "by_time": {f"{a}-{b}'": [round(float(p[w].mean()), 3), round(float(y[w].mean()), 3)]
                                            for a, b in ((5, 30), (35, 60), (65, 85)) for w in [(t >= a) & (t <= b)]}}
    out["leagues"] = {}
    for lg in sorted(set(data.league.tolist())):
        k = np.where(late & (data.league == lg))[0]
        if len(k) < MIN_TESTED:
            continue
        x = predictions(data, k, model, False)
        out["leagues"][lg] = [len(k), *(round(float(x[n][0].mean() - x[n][1].mean()), 3) for n in ("both score", "one more goal"))]
    return out

def main():
    if sys.argv[1:2] == ["collect"] and len(sys.argv) == 4:
        return collect(*sys.argv[2:])
    if sys.argv[1:] != ["fit"]:
        raise SystemExit(__doc__)
    with FILE.open(encoding="utf-8") as f:
        data = Data(f)
    test = report(data)
    model = fit(data, np.ones(len(data.day), bool))
    lm.WEIGHTS.write_text(json.dumps({"made": f"{date.today()}", "features": lm.FEATURES, **model, "test": test}, indent=1) + "\n")
    print(f"learned on {test['learned_on']}, tested on {test['tested_on']} later matches; draw {model['draw']}")
    for name, w in zip(lm.FEATURES, model["shots"]):
        print(f"  {name:<16}{w:+.3f}")
    for name, m in test["markets"].items():
        print(f"{name:<15} log loss {m['log_loss']} | score only {m['score_only']} | price and time only {m['price_and_time_only']}")
        print("   said > happened:", "  ".join(f"{a:.0%}>{b:.0%}" for a, b, _ in m["said_happened_n"].values()), "|", m["by_time"])
    print("league: matches, both score off by, one more goal off by", test["leagues"])

if __name__ == "__main__":
    main()
