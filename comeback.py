"""Strong favourite one goal behind: chance of a comeback and the lowest live price worth taking.

Goals follow the pre-match prices (Pinnacle without margin), spread over the minutes left. The two factors
below were fitted on league matches from August 2019 to July 2024. In the 448 later cases up to minute 70 the
favourite won 41% (estimate 41%) and avoided defeat in 70% (estimate 67%). Live odds are not in that data,
so it shows how often favourites come back, not that betting on it makes a profit.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

STRONG = 0.62           # pre-match win chance, about 1.55 or shorter at a bookmaker
LAST_MINUTE = 70        # later than this a comeback is rare
TARGET_EV = 0.03
FAV_FACTOR, OPP_FACTOR = 1.07, 0.92     # a favourite scores more than its pre-match rate once behind
KEY = "FAV_BEHIND"
# Favourites of 62% or more, first time one goal behind, up to minute 70, July 2023 to December 2026. Rule fits: 1,421 matches, won 53%,
# avoided defeat in 76% (48% and 73% since July 2025). Does not fit: 890, 27% and 56%. The price during the match already knows this,
# so the lowest prices below still decide.
RULE = "Your comeback rule fits: still likelier to win than the other team. Such teams won about 50 in 100 and avoided defeat in about 75.\n"
NO_RULE = "Your comeback rule does not fit: no longer the likelier winner. Such teams won 27 in 100 and avoided defeat in 56.\n"
_N = np.arange(11)

def _poisson(rate):
    return np.array([math.exp(-rate) * rate ** k / math.factorial(k) for k in _N])

@lru_cache(maxsize=512)
def rates(win, lose, over=None):
    """Expected goals (favourite, opponent) that give these pre-match chances."""
    def miss(x):
        m = np.outer(_poisson(math.exp(x[0])), _poisson(math.exp(x[1])))
        m /= m.sum()
        out = [np.tril(m, -1).sum() - win, np.triu(m, 1).sum() - lose]
        return out + [m[np.add.outer(_N, _N) > 2].sum() - over] if over else out
    return tuple(np.exp(least_squares(miss, [0.6, -0.1], max_nfev=50).x))

def _table(fair, minute):
    """Chances of the goals still to come (favourite down, opponent across) for a favourite that is one behind now."""
    left = 0.45 * (45 - minute) / 45 + 0.55 if minute <= 45 else max(0.01, 0.55 * (93 - minute) / 48)
    fav, opp = rates(*fair)
    fav, opp = fav * left * FAV_FACTOR, opp * left * OPP_FACTOR
    m = np.outer(_poisson(fav), _poisson(opp))
    return m / m.sum(), fav

def still_favourite(fair, minute):
    """Surya's comeback rule: one goal behind, but still likelier to win than the opponent."""
    m, _ = _table(fair, minute)
    lead = np.subtract.outer(_N, _N)
    return float(m[lead >= 2].sum()) > float(m[lead <= 0].sum())

def chances(fair, minute):
    """fair = (favourite wins, opponent wins, over 2.5 or None) -> chances when one goal behind now."""
    m, fav = _table(fair, minute)
    lead = np.subtract.outer(_N, _N)
    return {"win or draw": float(m[lead >= 1].sum()), "win": float(m[lead >= 2].sum()),
            "score again": 1 - math.exp(-fav)}

def lowest(chance):
    return math.ceil((1 + TARGET_EV) / chance * 100 - 1e-9) / 100

def two_prices(chance, good):
    """The prices of every live alert. good: the lowest price with our safety margin. Between break-even and good only a small stake fits."""
    even = math.ceil(100 / chance - 1e-9) / 100
    return f"good from {good:.2f}, small stake from {even:.2f}"

def favourite(slate_row):
    """Slate row -> (side "H"/"A", fair) for a strong favourite priced by Pinnacle, else None."""
    if "no Pinnacle 1X2" in (slate_row.get("flags") or "") or not slate_row.get("p_h"):
        return None
    h, a = float(slate_row["p_h"]), float(slate_row["p_a"])
    over = float(slate_row["p_o25"]) if slate_row.get("p_o25") and "no Pinnacle O2.5" not in slate_row["flags"] else None
    if max(h, a) < STRONG:
        return None
    return ("H", (h, a, over)) if h >= a else ("A", (a, h, over))

def plan(slate_row):
    """One line of prices to look for if this favourite goes one goal behind, or None."""
    found = favourite(slate_row)
    if not found:
        return None
    side, fair = found
    name = slate_row["home"] if side == "H" else slate_row["away"]
    c = {t: chances(fair, t) for t in (15, 30, 60)}
    table = " | ".join(f"{t}' {lowest(x['win or draw']):.2f} / {lowest(x['win']):.2f}" for t, x in c.items())
    return f"{name} ({fair[0]:.0%} before kickoff): {table}"

def alerts(rows, entries, find):
    """Live rows + today's watch list -> one alert per strong favourite that is one goal behind."""
    out = []
    for m in rows:
        entry = find(m, entries)
        if not entry or not entry.get("fair") or not 1 <= m["min"] <= LAST_MINUTE:
            continue
        me, them = (m["H"], m["A"]) if entry["fav_side"] == "H" else (m["A"], m["H"])
        if me["g"] - them["g"] != -1 or me["red"] > them["red"]:
            continue
        c = chances(tuple(entry["fair"]), m["min"])
        out.append({"key": (m["id"], KEY), "match": m, "team": me["name"], "chances": c,
                    "signal": f"{KEY} -> {me['name']}: win or draw / win",
                    "text": f"{me['name']} was {entry['fair'][0]:.0%} to win before kickoff and is one behind.\n"
                            + (RULE if still_favourite(tuple(entry["fair"]), m["min"]) else NO_RULE)
                            + "\n".join(f"{k}: {two_prices(p, lowest(p))} (chance {p:.0%})" for k, p in c.items())})
    return out
