"""Chance of a bet during a match, from the price before kickoff, the minute, the score, red cards and shots.

Each team's remaining goals follow its pre-match rate, the time left and what has happened so far. live_train.py
learns the weights from finished matches and writes live_model.json; test results are in the same file.
"""
import json
import math
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parent / "live_model.json"
FIRST_MINUTE, LAST_MINUTE = 5, 85       # outside this the model was not tested
_N = np.arange(13)
_FACT = np.array([math.factorial(k) for k in _N], float)

def _grid(home, away):
    """Chance of every (home, away) number of goals, one 13 x 13 table per row."""
    p = [np.exp(-r[:, None]) * r[:, None] ** _N / _FACT for r in (home, away)]
    m = p[0][:, :, None] * p[1][:, None, :]
    return m / m.sum((1, 2), keepdims=True)

_LEAD = np.subtract.outer(_N, _N)
_TOTAL = np.add.outer(_N, _N)

def rates(win, lose, over=None, line=2.5):
    """Expected goals (home, away) behind these pre-match chances. Takes arrays or single numbers."""
    win, lose = np.atleast_1d(win).astype(float), np.atleast_1d(lose).astype(float)
    known = np.zeros(len(win)) if over is None else np.isfinite(np.atleast_1d(over).astype(float)).astype(float)
    over = np.nan_to_num(np.atleast_1d(over).astype(float)) if over is not None else np.zeros(len(win))
    above = _TOTAL[None] > np.broadcast_to(np.nan_to_num(np.atleast_1d(line).astype(float), nan=2.5), win.shape)[:, None, None]

    def miss(x):
        m = _grid(*np.exp(x))
        return np.stack([(m * (_LEAD > 0)).sum((1, 2)) - win, (m * (_LEAD < 0)).sum((1, 2)) - lose,
                         ((m * above).sum((1, 2)) - over) * known], 1)
    x = np.stack([0.3 + win - lose, 0.3 - win + lose])
    for _ in range(12):
        r = miss(x)
        j = np.stack([(miss(x + np.eye(2)[k][:, None] * 1e-4) - r) / 1e-4 for k in (0, 1)], 2)
        a = np.einsum("nij,nik->njk", j, j) + np.eye(2) * 1e-6
        x = x - np.clip(np.linalg.solve(a, np.einsum("nij,ni->nj", j, r)[:, :, None])[:, :, 0].T, -0.7, 0.7)
        x = np.clip(x, -3.5, 2.0)
    return np.exp(x)

def usual_over(win, draw, lose):
    """Usual chance of over 2.5 goals at these win prices, for matches without a goals price. Fitted on 6,261 matches
    before 2026. Without it, chances of both teams scoring and more goals came out about 4 to 5 points too low."""
    return float(np.clip(1.236 - 2.517 * draw - 0.348 * abs(win - lose), 0.3, 0.85))

FEATURES = ["constant", "home", "own rate", "other rate", "one up", "two up", "one down", "two down",
            "up late", "down late", "level late", "man more", "man fewer",
            "own shots", "own on target", "own corners", "other shots", "other on target", "other corners"]
SCORE_ONLY = FEATURES.index("own shots")

def features(minute, home, rate, other_rate, me, them, played):
    """One row per team. me and them: dicts of arrays with g, red, sh, sot, crn. played: share of goals so far."""
    lead = me["g"] - them["g"]
    late = minute / 90 - 0.5
    men = them["red"] - me["red"]

    def pace(team, key, usual, extra, r):       # above 0 = more than a team with this pre-match rate usually has
        return np.log((team[key] + extra) / (usual * (r / 1.35) ** 0.6 * played + extra))
    shots = [pace(t, k, u, e, r) for t, r in ((me, rate), (them, other_rate))
             for k, u, e in (("sh", 12.5, 3), ("sot", 4.4, 1.5), ("crn", 4.9, 2))]
    return np.stack([np.ones_like(rate), np.broadcast_to(home, rate.shape) * 1.0, np.log(rate), np.log(other_rate),
                     lead == 1, lead >= 2, lead == -1, lead <= -2, (lead > 0) * late, (lead < 0) * late, (lead == 0) * late,
                     np.clip(men, 0, 2), np.clip(-men, 0, 2), *shots], 1).astype(float)

def load():
    return json.loads(WEIGHTS.read_text(encoding="utf-8"))

def goals_to_come(model, minute, rate_h, rate_a, home, away, shots=True):
    """Expected goals from now on (home, away)."""
    left = np.asarray(model["left"])[np.asarray(minute, int)]
    w = np.asarray(model["shots" if shots else "score only"])
    out = []
    for is_home, r, o, me, them in ((1, rate_h, rate_a, home, away), (0, rate_a, rate_h, away, home)):
        x = features(minute, is_home, r, o, me, them, 1 - left)
        out.append(left * np.exp(x[:, :len(w)] @ w))
    return out

def table(come_h, come_a, goals_h, goals_a, draw=0.0):
    """Every final result: (chances, home goals, away goals). draw: how much likelier a level finish is
    than two unrelated goal counts would give."""
    h, a = goals_h[:, None, None] + _N[:, None], goals_a[:, None, None] + _N
    m = _grid(come_h, come_a) * np.exp(draw * (h == a))
    return m / m.sum((1, 2), keepdims=True), h, a

def finals(model, minute, rate_h, rate_a, home, away, shots=True):
    """table() from the match state. draw fades with the share of goals still to come."""
    minute = np.asarray(minute, int)
    come = goals_to_come(model, minute, rate_h, rate_a, home, away, shots)
    draw = model["draw"] * np.asarray(model["left"])[minute][:, None, None]
    return table(*come, home["g"], away["g"], draw)
