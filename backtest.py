"""Walk-forward backtest: every prediction uses only matches played before it."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from core import CORE, HERE, PARAMS, DixonColes, blend, devig, load_matches

def walk_forward(d, start, end, refit_days=14, **params):
    rows = []
    for lg in CORE:
        g = d[d.league == lg]
        t, warm = pd.Timestamp(start), None
        while t < pd.Timestamp(end):
            nxt = t + pd.Timedelta(days=refit_days)
            test = g[(g.date >= t) & (g.date < min(nxt, pd.Timestamp(end)))]
            if len(test):
                try:
                    warm = model = DixonColes(**params).fit(g, t, warm=warm)
                except ValueError:
                    t = nxt
                    continue
                for r in test.itertuples():
                    if not model.ready(r.home, r.away):
                        continue
                    p = model.predict(r.home, r.away)
                    rows.append({"league": lg, "date": r.date, "hg": r.hg, "ag": r.ag,
                                 "H": p["H"], "D": p["D"], "A": p["A"], "O": p["O"], "U": p["U"],
                                 "oh": r.oh, "od": r.od, "oa": r.oa, "oo": r.oo, "ou": r.ou})
            t = nxt
    return pd.DataFrame(rows)

def _arrays(x, market):
    if market == "1x2":
        cols, odds = ["H", "D", "A"], ["oh", "od", "oa"]
        y = np.select([x.hg > x.ag, x.hg == x.ag], [0, 1], 2)
    else:
        cols, odds = ["O", "U"], ["oo", "ou"]
        y = np.where(x.hg + x.ag >= 3, 0, 1)
    pm = x[cols].to_numpy(float)
    od = x[odds].to_numpy(float)
    mk = [devig(o) for o in od]
    ok = np.array([m is not None for m in mk])
    return pm[ok], np.vstack([m for m in mk if m is not None]), od[ok], y[ok], x.date.to_numpy()[ok]

def logloss(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))))

def fit_weight(pm, mk, y):
    f = lambda w: logloss(np.vstack([blend(a, b, w) for a, b in zip(pm, mk)]), y)
    return float(minimize_scalar(f, bounds=(0, 1), method="bounded").x)

def bet_sim(p, odds, y, threshold, seed=1):
    """Flat 1-unit bet on the best-EV outcome when EV >= threshold."""
    e = p * odds - 1
    pick = e.argmax(1)
    take = e[np.arange(len(y)), pick] >= threshold
    pnl = np.where(pick == y, odds[np.arange(len(y)), pick] - 1, -1.0)[take]
    if not len(pnl):
        return {"bets": 0, "roi_pct": None, "ci95_pct": None}
    boot = np.random.default_rng(seed).choice(pnl, (4000, len(pnl))).mean(1) * 100
    return {"bets": int(len(pnl)), "roi_pct": round(float(pnl.mean() * 100), 2),
            "ci95_pct": [round(float(q), 2) for q in np.percentile(boot, [2.5, 97.5])]}

def calibration(p, y, bins=(0, .2, .3, .4, .5, .6, .7, 1.0001)):
    flat_p, hit = p.ravel(), (np.arange(p.shape[1])[None, :] == y[:, None]).ravel()
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (flat_p >= lo) & (flat_p < hi)
        if m.sum():
            out.append({"range": f"{lo:.1f}-{min(hi, 1):.1f}", "n": int(m.sum()),
                        "predicted": round(float(flat_p[m].mean()), 3),
                        "actual": round(float(hit[m].mean()), 3)})
    return out

def per_league(test, weights):
    """Out-of-sample log loss and flat-stake ROI for each league."""
    out = {}
    for lg, x in test.groupby("league", sort=False):
        out[lg] = {}
        for market in ("1x2", "ou"):
            pm, mk, od, y, _ = _arrays(x, market)
            bl = np.vstack([blend(a, b, weights[market]) for a, b in zip(pm, mk)])
            out[lg][market] = {
                "matches": int(len(y)),
                "logloss": {"model": round(logloss(pm, y), 4), "bookmaker": round(logloss(mk, y), 4),
                            "blend": round(logloss(bl, y), 4)},
                "roi_model_ev>=0.03": bet_sim(pm, od, y, 0.03),
            }
    return out

def tune(d):
    base = dict(PARAMS)
    trials = [("base", {})] + [(k, {k: v}) for k, vals in
              {"xi": [0.001, 0.0035], "l2": [0.5, 4.0], "l2_home": [8.0, 1000.0], "sot": [0.0, 0.8]}.items()
              for v in vals]
    for name, change in trials:
        x = walk_forward(d, "2019-07-01", "2022-07-01", **{**base, **change})
        pm, _, _, y, _ = _arrays(x, "1x2")
        po, _, _, yo, _ = _arrays(x, "ou")
        print(f"{str(change or base):60s} 1x2={logloss(pm, y):.5f} ou={logloss(po, yo):.5f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto", choices=["auto", "fd", "github"])
    ap.add_argument("--file", help="local Matches.csv")
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    d = load_matches(a.source, a.file)
    if a.tune:
        return tune(d)
    end = d.date.max() + pd.Timedelta(days=1)
    val = walk_forward(d, "2019-07-01", "2022-07-01")
    test = walk_forward(d, "2022-07-01", end)
    report = {"data_through": str(d.date.max().date()), "params": PARAMS,
              "validation": "2019-07 to 2022-06", "test": f"2022-07 to {d.date.max():%Y-%m}"}
    weights = {}
    for market in ("1x2", "ou"):
        vm, vk, _, vy, _ = _arrays(val, market)
        w = weights[market] = fit_weight(vm, vk, vy)
        pm, mk, od, y, _ = _arrays(test, market)
        bl = np.vstack([blend(x, k, w) for x, k in zip(pm, mk)])
        freq = np.bincount(vy, minlength=pm.shape[1]) / len(vy)
        report[market] = {
            "matches": int(len(y)), "model_weight_in_blend": round(w, 3),
            "logloss": {"league_average_guess": round(logloss(np.tile(freq, (len(y), 1)), y), 4),
                        "model": round(logloss(pm, y), 4), "bookmaker": round(logloss(mk, y), 4),
                        "blend": round(logloss(bl, y), 4)},
            "flat_bets_model_only": {f"ev>={t}": bet_sim(pm, od, y, t) for t in (0.0, 0.05, 0.10)},
            "flat_bets_blend": {f"ev>={t}": bet_sim(bl, od, y, t) for t in (0.0, 0.02, 0.05)},
            "calibration_model": calibration(pm, y),
        }
    report["per_league"] = per_league(test, weights)
    (HERE / "backtest_report.json").write_text(json.dumps(report, indent=2))
    (HERE / "weights.json").write_text(json.dumps(weights))
    print(json.dumps({k: v for k, v in report.items() if k != "per_league"}, indent=1)[:900])
    print(f"\n{'lg':4s} {'n':>5s} | 1X2 model  book   ROI% [95% range]      | O/U model  book   ROI% [95% range]")
    for lg, m in report["per_league"].items():
        cells = []
        for k in ("1x2", "ou"):
            ll, r = m[k]["logloss"], m[k]["roi_model_ev>=0.03"]
            cells.append(f"{ll['model']:.4f} {ll['bookmaker']:.4f} {r['roi_pct']:6.1f} {str(r['ci95_pct']):16s}")
        print(f"{lg:4s} {m['1x2']['matches']:5d} | {cells[0]} | {cells[1]}")

if __name__ == "__main__":
    main()
