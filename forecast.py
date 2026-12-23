"""AI_DAFA 3 forecast: Pinnacle's margin-free price, corrected by recent form.

  python forecast.py test     season by season: learn on earlier seasons, predict the next one
  python forecast.py train    learn on everything in cache/ and write forecast.json

The old model tried to replace the bookmaker's price and lost to it. This one starts from that price and learns
only where it tends to move before kickoff: 90% of what it learns from is the closing price, 10% the result.
Matches without league history (cups, extra leagues) get only the small favourite and draw corrections.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core import CACHE, CORE, HERE

WEIGHTS = HERE / "forecast.json"
L2, CLOSE_SHARE = 300, 0.9      # chosen on 2019-23 only
FORM = ("res", "gd", "sot", "sh", "cor")            # result against the odds, then goal, on-target, shot and corner difference
SIDE = [f + k for f in FORM for k in ("6", "20")] + ["rest", "sup", "one"]      # move home against away
DRAW = ["tot20", "sotT20", "one", "asup"]                                       # move the draw
RAW = {"HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag", "HST": "hst", "AST": "ast",
       "HS": "hs", "AS": "as_", "HC": "hc", "AC": "ac"}
PRICES = [book + side for book in ("PS", "Avg", "BbAv", "PSC", "AvgC", "B365", "Max") for side in "HDA"]

def devig_rows(odds):
    """core.devig() for many matches at once. Rows with a missing price come back empty."""
    with np.errstate(divide="ignore", invalid="ignore"):
        q = 1 / np.asarray(odds, float)
    ok = (np.isfinite(q) & (q > 0) & (q < 1)).all(1)
    q[~ok] = 0.3
    lo, hi = np.full(len(q), 0.5), np.full(len(q), 2.5)
    for _ in range(50):
        k = (lo + hi) / 2
        high = (q ** k[:, None]).sum(1) > 1
        lo, hi = np.where(high, k, lo), np.where(high, hi, k)
    p = q ** k[:, None]
    p /= p.sum(1, keepdims=True)
    p[~ok] = np.nan
    return p

def history():
    """Every match in cache/, with chances before kickoff (h, d, a) and at the close (ch, cd, ca)."""
    frames = []
    for f in sorted(CACHE.glob("*_*.csv")):
        league, season = f.stem.split("_")
        if league in CORE:
            d = pd.read_csv(f, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
            frames.append(d.reindex(columns=["Date", *RAW, *PRICES]).assign(league=league, season=season))
    if not frames:
        raise RuntimeError("No football-data files in cache/. Run paper.py signals first.")
    d = pd.concat(frames, ignore_index=True).rename(columns=RAW)
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed", errors="coerce")
    d = d.dropna(subset=["date", "home", "away", "hg", "ag"])
    def chances(*books):        # the first of these that has all three prices
        out = np.full((len(d), 3), np.nan)
        for b in books:
            cols = d[[b + s for s in "HDA"]].apply(pd.to_numeric, errors="coerce")
            out = np.where(np.isnan(out), devig_rows(cols), out)
        return out
    d[["h", "d", "a"]] = chances("PS", "Avg", "BbAv")
    d[["ch", "cd", "ca"]] = chances("PSC", "AvgC")
    keep = ["league", "season", "date", "home", "away", "hg", "ag", "hst", "ast", "hs", "as_", "hc", "ac",
            "h", "d", "a", "ch", "cd", "ca", "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "MaxH", "MaxD", "MaxA"]
    d = d.reindex(columns=keep)
    d[keep[5:]] = d[keep[5:]].apply(pd.to_numeric, errors="coerce")
    return d.sort_values(["date", "league", "home"]).reset_index(drop=True)

def features(d):
    """One row of inputs per match, from each team's earlier league matches only. Upcoming matches have no goals yet."""
    pts = lambda x, y: np.select([x > y, x == y, x < y], [3.0, 1.0, 0.0], np.nan)
    sides = []
    for s in (1, -1):
        mine, other, win = (d.hg, d.ag, d.h) if s == 1 else (d.ag, d.hg, d.a)
        sides.append(pd.DataFrame({
            "i": d.index, "s": s, "league": d.league, "team": d.home if s == 1 else d.away, "date": d.date,
            "res": pts(mine, other) - 3 * win - d.d, "gd": mine - other, "sot": s * (d.hst - d.ast),
            "sh": s * (d.hs - d.as_), "cor": s * (d.hc - d.ac), "tot": d.hg + d.ag, "sotT": d.hst + d.ast}))
    x = pd.concat(sides).sort_values(["league", "team", "date", "i"]).reset_index(drop=True)
    by = x.groupby(["league", "team"])
    out = {"rest": (x.date - by.date.shift()).dt.days.clip(1, 21)}
    for f in (*FORM, "tot", "sotT"):
        out[f + "6"] = by[f].transform(lambda v: v.shift().rolling(6, min_periods=3).mean())
        out[f + "20"] = by[f].transform(lambda v: v.shift().ewm(halflife=12, min_periods=5).mean())
    out = pd.DataFrame(out).assign(i=x.i, s=x.s)
    home, away = (out[out.s == s].set_index("i").reindex(d.index) for s in (1, -1))
    f = home[[k + n for k in FORM for n in ("6", "20")]] - away[[k + n for k in FORM for n in ("6", "20")]]
    f["rest"] = (home.rest - away.rest).clip(-7, 7)
    f["tot20"], f["sotT20"] = home.tot20 + away.tot20, home.sotT20 + away.sotT20
    f["sup"] = np.log(d.h / d.a)
    f["asup"], f["one"] = f["sup"].abs(), 1.0
    return f

def _chances(w, S, D, base):
    side, draw = S @ w[:S.shape[1]], D @ w[S.shape[1]:]
    z = base + np.c_[side, draw, -side]
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

def _inputs(f, mean, scale):
    f = f.copy()
    for k, m in mean.items():
        f[k] = f[k] - m
    f = f.fillna(0) / pd.Series(scale)      # unknown form counts as average
    return f[SIDE].to_numpy(), f[DRAW].to_numpy()

def fit(d, f):
    ok = d[["h", "ch", "hg"]].notna().all(axis=1)
    d, f = d[ok], f[ok]
    mean = {k: float(f[k].mean()) for k in ("tot20", "sotT20")}
    scale = {k: float(f[k].std()) or 1.0 for k in f}       # an input that never varies (such as "one") stays as it is
    S, D = _inputs(f, mean, scale)
    base = np.log(d[["h", "d", "a"]].to_numpy())
    result = np.c_[d.hg > d.ag, d.hg == d.ag, d.hg < d.ag].astype(float)
    target = CLOSE_SHARE * d[["ch", "cd", "ca"]].to_numpy() + (1 - CLOSE_SHARE) * result
    def loss(w):
        p = _chances(w, S, D, base)
        g = p - target
        return (-(target * np.log(p)).sum() + L2 * (w @ w)) / len(d), \
               (np.r_[S.T @ (g[:, 0] - g[:, 2]), D.T @ g[:, 1]] + 2 * L2 * w) / len(d)
    w = minimize(loss, np.zeros(len(SIDE) + len(DRAW)), jac=True, method="L-BFGS-B").x
    return {"side": dict(zip(SIDE, map(float, w))), "draw": dict(zip(DRAW, map(float, w[len(SIDE):]))),
            "mean": mean, "scale": scale, "matches": int(len(d)), "through": str(d.date.max().date())}

def predict(model, d, f):
    """(matches, 3) chances of home, draw, away."""
    w = np.array([model["side"][k] for k in SIDE] + [model["draw"][k] for k in DRAW])
    return _chances(w, *_inputs(f, model["mean"], model["scale"]), np.log(d[["h", "d", "a"]].to_numpy(float)))

def upcoming(rows, past=None):
    """Forecast for new matches: dicts with league, date, home, away and Pinnacle's fair h, d, a. -> array like predict()."""
    model = json.loads(WEIGHTS.read_text())
    new = pd.DataFrame(rows)
    new["date"] = pd.to_datetime(new["date"])
    d = new if past is None else pd.concat([past, new], ignore_index=True)
    d = d.reindex(columns=["league", "date", "home", "away", "hg", "ag", "hst", "ast", "hs", "as_", "hc", "ac", "h", "d", "a"])
    num = d.columns[4:]
    d[num] = d[num].astype(float)
    last = d.index[-len(new):]
    return predict(model, d.loc[last], features(d).loc[last])

# ---------------------------------------------------------------- honest test
def walk_forward(d, f, first="1920"):
    """Chances for every season from `first`, each from a model that saw only earlier seasons."""
    p = np.full((len(d), 3), np.nan)
    for s in sorted(x for x in d.season.unique() if x >= first):
        now = (d.season == s).to_numpy()
        p[now] = predict(fit(d[d.season < s], f[d.season < s]), d[now], f[now])
    return p

def _roi(price, won):
    x = np.where(won, price - 1, -1.0)
    return {"bets": int(len(x)), "won_pct": round(100 * float(won.mean()), 1), "profit_pct": round(100 * float(x.mean()), 1),
            "give_or_take": round(196 * float(x.std()) / len(x) ** 0.5, 1)} if len(x) else {"bets": 0}

def test():
    d = history()
    p = walk_forward(d, features(d))
    ok = d[["h", "ch", "B365H", "AvgH", "MaxH"]].notna().all(axis=1).to_numpy() & ~np.isnan(p[:, 0])
    d, p = d[ok].reset_index(drop=True), p[ok]
    y = np.select([d.hg > d.ag, d.hg == d.ag], [0, 1], 2)
    won = y[:, None] == np.arange(3)
    market, close = d[["h", "d", "a"]].to_numpy(), d[["ch", "cd", "ca"]].to_numpy()
    one, avg, best = (d[[b + s for s in "HDA"]].to_numpy() for b in ("B365", "Avg", "Max"))
    best = np.where(best > 1.12 * avg, np.nan, best)        # drop prices that look like typing errors
    miss = lambda q: -np.log(q[won])
    out = {"matches": len(d), "seasons": f"{d.season.min()} to {d.season.max()}", "log_loss": {}, "bets": {}}
    for name, m in (("chosen on 1920-2223", d.season < "2324"), ("not used for choices, 2324-2627", d.season >= "2324")):
        m = m.to_numpy()
        gain = miss(p)[m] - miss(market)[m]
        out["log_loss"][name] = {
            "market": round(float(miss(market)[m].mean()), 5), "forecast": round(float(miss(p)[m].mean()), 5),
            "closing": round(float(miss(close)[m].mean()), 5), "t": round(float(gain.mean() / gain.std() * m.sum() ** 0.5), 1)}
    win = np.ones_like(won)
    win[:, 1] = False           # no draws
    short = win & (one >= 1.2) & (one <= 2.2)
    out["bets"] = {
        "every side priced 1.20-2.20, one bookmaker": _roi(one[short], won[short]),
        "market rule: worth at least 100%": _roi(one[(m := short & (market * one >= 1))], won[m]),
        "forecast rule BET: worth at least 100%": _roi(one[(m := short & (p * one >= 1))], won[m]),
        "forecast rule LEAN: worth 98 to 100%": _roi(one[(m := short & (p * one >= 0.98) & (p * one < 1))], won[m]),
        "best price of all bookmakers, any odds to 4.50, worth at least 100%":
            _roi(best[(m := win & (best >= 1.2) & (best <= 4.5) & (p * best >= 1))], won[m]),
        "the same with the market's chances": _roi(best[(m := win & (best >= 1.2) & (best <= 4.5) & (market * best >= 1))], won[m]),
    }
    top = np.arange(10) / 10
    out["calibration"] = {f"{lo:.0%}-{lo + 0.1:.0%}": [int(m.sum()), round(float(p[m].mean()), 3), round(float(won[m].mean()), 3)]
                          for lo in top if (m := (p >= lo) & (p < lo + 0.1)).sum() > 50}
    return out

if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        result = test()
        (HERE / "forecast_report.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    elif sys.argv[1:] == ["train"]:
        d = history()
        model = fit(d, features(d))
        WEIGHTS.write_text(json.dumps(model, indent=1))
        print(f"Learned from {model['matches']} matches to {model['through']}")
    else:
        raise SystemExit(__doc__)
