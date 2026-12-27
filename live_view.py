"""What the live board knows about a match beyond the score: the price before kickoff, the live model's chances, DraftKings' live price.

star_board.py uses this for every star. The price before kickoff comes from the nightly list (Pinnacle) or from ESPN, both free, and is
asked for once per match. DraftKings' live price is only a second opinion and the record that shows later whether stars make money:
bets are placed at Dafabet, whose price can differ.
"""
import csv
import json
import time
import urllib.request
from datetime import datetime

import comeback
import live_board
import live_check
import live_model
from core import LIVE_LEAGUES
from live_train import decimal

PRICES = live_board.APP / "live_prices_steady.csv"     # live_prices.csv, used until 27 Dec 2026, took prices at first sight: some belong to another score
FIELDS = ["at_ist", "match_id", "signal_key", "bet", "minute", "score", "chance", "lowest", "price"]
STEADY = 45                 # seconds the score and red cards must stand before a live price is taken
MAX_ASKS = 15               # looks at one score before giving up on a price that never moves
ASK_AGAIN = 600             # seconds before a match without a price is asked for again
SURE = 0.70                 # the board's own limit for a verified star
OTHERS = ("home", "away", "home-dnb", "away-dnb", "btts", "home-dc", "away-dc")     # Surya's bet types in order, no goal lines
LEG_PRICE = 1.17            # Surya's lowest price for any bet
ENOUGH = 200                # finished alerts before the money line says anything


def share(won_lost):
    """Chance of a bet when a returned stake counts as no bet."""
    won, lost = won_lost
    return won / (won + lost) if won + lost > 1e-6 else None


class View:
    def __init__(self):
        self.model, self.before, self.asked, self.looks = live_model.load(), {}, {}, {}
        self.priced = {(r["match_id"], r["signal_key"]): (r["bet"], float(r["price"] or 0)) for r in saved()}      # alert -> its bet and first proven live price

    def refresh(self):
        """Keep today's price list fresh, so the board needs no other cell."""
        live_check.refresh_list()

    def price(self, m):
        """[home, draw, away, goal line, over] from before kickoff, or None."""
        if m["id"] not in self.before and time.time() - self.asked.get(m["id"], 0) > ASK_AGAIN:
            self.asked[m["id"]] = time.time()
            if found := live_check.price_before(m)[0]:
                self.before[m["id"]] = found
        return self.before.get(m["id"])

    def chances(self, m):
        """{bet: chance} for every bet of live_check.menu, or {} when the model can't judge this match now."""
        if live_check.no_answer(m, self.model) or not (before := self.price(m)):
            return {}
        return {b: p for b, x in live_check.chances(m, before, self.model).items() if (p := share(x)) is not None}

    def lowest(self, m, chance):
        """The same lowest price as Quick live check."""
        return live_check.lowest(chance, m["lg"] in self.model["test"]["leagues"])

    def also(self, m, chances, bet):
        """Up to two more of Surya's bet types that are likely, but not so sure that the price must be under LEG_PRICE. '' without any."""
        found = [(b, chances[b]) for b in OTHERS if b != bet and SURE <= chances.get(b, 0) <= 1 / LEG_PRICE]
        names = [f"{live_check.bet_name(b, m['H']['name'], m['A']['name'])} {p:.0%}, {comeback.two_prices(p, self.lowest(m, p))}"
                 for b, p in sorted(found, key=lambda x: -x[1])[:2]]
        return f"Also likely: {' | '.join(names)}" if names else ""

    def fresh_prices(self, m):
        """DraftKings' live prices once they are proven to belong to this score, else {}.

        ESPN gives no time with a price. It can still be the one from before a goal, already count a penalty that is not in the score, or stand
        still for minutes. So the score and red cards must have stood for STEADY seconds and the price must have moved in that time."""
        state = m["H"]["g"], m["A"]["g"], m["H"]["red"], m["A"]["red"]
        look = self.looks.get(m["id"])
        if not look or look["state"] != state:
            look = self.looks[m["id"]] = {"state": state, "since": time.time(), "first": ask_prices(m), "asked": 0}
            return {}
        if time.time() - look["since"] < STEADY or look["asked"] >= MAX_ASKS:
            return {}
        look["asked"] += 1
        now = ask_prices(m)
        if not look["first"]:       # suspended or not reachable at the first look, so there is nothing to compare with yet
            look["first"] = now
        return now if now != look["first"] else {}

    def add_prices(self, alerts):
        """Give alerts DraftKings' live price from the first look at which it is proven fresh, and save it then. alerts: dicts with key, match, bet, chance, min_odds."""
        new = [r for r in alerts if r["key"] not in self.priced]
        prices = {i: self.fresh_prices(m) for i, m in {r["match"]["id"]: r["match"] for r in new}.items()}
        for r in new:
            if price := prices[r["match"]["id"]].get(r["bet"]):
                self.priced[r["key"]] = r["bet"], price
                save(r["match"], r["key"][1], r["bet"], r["chance"], r["min_odds"], price)
        for r in alerts:
            bet, price = self.priced.get(r["key"], ("", 0))
            r["price"] = price if bet == r["bet"] else 0        # a star can change its bet with the score

    def favourite(self, m):
        """A watch-list entry for comeback.alerts() when one team is a goal behind, or None."""
        if abs(m["H"]["g"] - m["A"]["g"]) != 1 or not (before := self.price(m)):
            return None
        home, _, away, line, over = before
        side, win, lose = ("H", home, away) if home >= away else ("A", away, home)
        if win < comeback.STRONG or (m["H"] if side == "H" else m["A"])["g"] > (m["A"] if side == "H" else m["H"])["g"]:
            return None
        return {"league": m["lg"], "home": m["H"]["full_name"], "away": m["A"]["full_name"], "fav_side": side,
                "fair": [win, lose, over if line == 2.5 else None]}


# ---------------------------------------------------------------- DraftKings' live price
def money(side):
    """American odds of one side, wherever ESPN put them -> decimal or None."""
    side = side or {}
    now = ((side.get("current") or {}).get("moneyLine") or {})
    return decimal(side.get("moneyLine")) or decimal(now.get("american"))


def live_prices(summary):
    """ESPN match summary -> {bet: price} from DraftKings' live odds. Draw No Bet and Double Chance are worked out from the win prices."""
    row = next((o for o in summary.get("odds") or [] if o.get("provider", {}).get("name") == "DraftKings - Live Odds"), None)
    if not row:
        return {}
    out, x = {}, [money(row.get(k)) for k in ("homeTeamOdds", "drawOdds", "awayTeamOdds")]
    if all(x) and 1 < sum(1 / v for v in x) < 1.25:
        h, d, a = x
        out = {"home": h, "draw": d, "away": a, "home-dnb": h * (d - 1) / d, "away-dnb": a * (d - 1) / d,
               "home-dc": h * d / (h + d), "away-dc": a * d / (a + d)}
    goals = [decimal(row.get(k)) for k in ("overOdds", "underOdds")]
    if row.get("overUnder") and all(goals) and 1 < sum(1 / v for v in goals) < 1.25:
        out[f"over-{row['overUnder']:g}"], out[f"under-{row['overUnder']:g}"] = goals
    return {k: round(v, 2) for k, v in out.items() if v > 1}


def ask_prices(m):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{LIVE_LEAGUES[m['lg']]}/summary?event={m['id']}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return live_prices(json.loads(r.read().decode("utf-8")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


# ---------------------------------------------------------------- the price record
def saved():
    if not PRICES.exists():
        return []
    with PRICES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(m, key, bet, chance, lowest, price):
    """Our chance and DraftKings' live price at the first look at which that price is proven fresh."""
    new = not PRICES.exists() or PRICES.stat().st_size == 0
    with PRICES.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({"at_ist": f"{datetime.now(live_board.IST):%Y-%m-%d %H:%M:%S}", "match_id": m["id"], "signal_key": key, "bet": bet,
                    "minute": m["min"], "score": f"{m['H']['g']}-{m['A']['g']}", "chance": round(chance, 4), "lowest": lowest or "", "price": price or ""})


def profit(settled):
    """[(row, profit on a stake of 1)] for every saved price whose match is finished. settled: rows of board_alerts_settled.csv."""
    final = {r["match_id"]: r["ft_score"] for r in settled}
    out = []
    for r in saved():
        if r["price"] and r["match_id"] in final:
            x = float(live_check.outcome(r["bet"], *(int(v) for v in final[r["match_id"]].split("-"))))
            out.append((r, x * (float(r["price"]) - 1) if x > 0 else x))
    return out


def print_profit(settled):
    rows = profit(settled)
    good = [(r, x) for r, x in rows if r["lowest"] and float(r["price"]) >= float(r["lowest"])]
    print("\nMoney at the live price saved with each alert (DraftKings, ₹100 a bet):")
    for name, found in (("every alert", rows), ("only at our lowest price or higher", good)):
        n = [(r, x) for r, x in found if x]
        print(f"- {name}: " + (f"{len(found)} bets, expected {sum(float(r['chance']) for r, _ in n) / max(1, len(n)):.0%} to win, won {sum(x > 0 for _, x in n) / max(1, len(n)):.0%}, ₹{100 * sum(x for _, x in found) / len(found):+.1f} per ₹100" if found else "none finished yet")
              + (f". Too few to judge under {ENOUGH}." if 0 < len(found) < ENOUGH else ""))
