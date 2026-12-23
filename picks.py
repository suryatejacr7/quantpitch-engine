"""AI_DAFA 3 daily picks: at most one bet per match, in plain words.

  python picks.py nightly                     forecast the saved matches, log the picks on paper, write PICKS.md
  python picks.py show --bankroll 3100        print the picks again from the saved list (no odds requests)

BET   a win worth at least its price by the forecast (100%). Other bet types, and leagues outside the ten the
      forecast was tested on, must be worth 2% more than their price and get the small stake.
LEAN  the same, up to 2% short of that. Such wins about broke even in seven seasons, so they get no stake.
Stakes are a share of the bankroll and go up a level only when the logged bets earn it (LEVELS).
Both kinds are logged in the ledger ("pick" and "lean"), so the results show whether the rule works.
"""
import argparse
import math

import forecast
import paper
from core import CORE, LIVE_LEAGUES
from shortlist import classify_tier

MIN_PRICE, MAX_PRICE = 1.20, 2.20       # the range the win rule was tested in
MIN_CHANCE = 0.45
SLACK = 0.02                            # how far short of BET a LEAN may be
MAX_BETS = 4                            # stakes a day, best chances first
# (finished bets needed, share of the bankroll for tested wins at 60% or more, share for every other bet)
LEVELS = [(0, 0.03, 0.015), (50, 0.04, 0.02), (100, 0.05, 0.025), (200, 0.07, 0.035)]
SAFE = (0.02, 0.01)                     # below LOW_BANKROLL
LOW_BANKROLL, FLOOR = 1800, 1200        # never stake below the floor
DAY_CAP = 0.12                          # share of the bankroll at stake on one day
# Favourites of tiers S, A and B at half-time, fitted on 4,803 league matches from 2016 to 2026: log-odds = a + b * log-odds
# of the pre-match chance. "safe" is the win at 0-0 when a draw returns the stake, and win or draw at 0-1.
HALF_TIME = {"level": {"win": (-0.300, 0.782), "safe": (0.750, 1.023)}, "behind": {"win": (-1.419, 0.839), "safe": (-0.066, 0.713)}}
HALF_TIME_EV = 0.03
CUPS = {"EFL", "CDR", "CIT", "KSC", "SSC", "JEC", "TKC", "FAC", "DFB"}
NAMES = {"E0": "Premier League", "D1": "Bundesliga", "SP1": "La Liga", "I1": "Serie A", "F1": "Ligue 1", "E1": "Championship",
         "D2": "2. Bundesliga", "N1": "Eredivisie", "P1": "Liga Portugal", "T1": "Süper Lig", "UCL": "Champions League",
         "UEL": "Europa League", "SC0": "Scottish Premiership", "B1": "Belgian Pro League", "JPN": "J League",
         "AUS": "A-League", "KSA": "Saudi Pro League", "EFL": "English League Cup", "CDR": "Copa del Rey",
         "CIT": "Coppa Italia", "IDN": "Indonesia Liga 1", "BRA": "Brazil Serie A", "KSC": "Saudi King's Cup",
         "SSC": "Saudi Super Cup", "JEC": "Emperor Cup", "TKC": "Turkish Cup",
         "THA": "Thai League 1", "MYS": "Malaysia Super League", "UAE": "UAE Pro League", "AUSW": "A-League Women",
         "IND": "Indian Super League", "IND2": "I-League", "ACL": "AFC Champions League Elite",
         "ACL2": "AFC Champions League Two", "ASC": "AFC Asian Cup"}

def fair_price(r):
    """Pinnacle's fair chances for a slate row, or None when it had no price."""
    if "no Pinnacle 1X2" in (r.get("flags") or "") or not r.get("p_h"):
        return None
    return [float(r[k]) for k in ("p_h", "p_d", "p_a")]

def add_forecast(slate, past=None):
    """Fill f_h, f_d, f_a. Without past matches every game gets only the general corrections."""
    todo = [r for r in slate if fair_price(r)]
    if todo:
        rows = [{"league": r["league"], "date": r["kickoff_utc"][:10], "home": r["home"], "away": r["away"],
                 **dict(zip(("h", "d", "a"), fair_price(r)))} for r in todo]
        for r, p in zip(todo, forecast.upcoming(rows, past)):
            r["f_h"], r["f_d"], r["f_a"] = (round(float(v), 4) for v in p)

def bets(r):
    """Every bet on this match with its lowest price for BET, best type first."""
    if not r.get("f_h"):
        return []
    out = []
    for o in paper.options({**r, "p_h": r["f_h"], "p_d": r["f_d"], "p_a": r["f_a"]}):
        if not o["tested"] or o["name"] == "Draw" or o["selection"] == "12" or o["p"] < MIN_CHANCE:
            continue
        if o["bet"] == "Win" and r["league"] in CORE:
            o["low"] = math.ceil(100 / o["p"] - 1e-9) / 100
        out.append(o)
    return sorted(out, key=lambda o: paper.BETS.index(o["bet"]))

def choose(r):
    """-> (grade, bet) with grade BET, LEAN or SKIP. For SKIP the bet is the one closest to its lowest price, or None."""
    every = bets(r)
    priced = [o for o in every if o["price"] and MIN_PRICE <= o["price"] <= MAX_PRICE]
    for grade, short in (("BET", 0), ("LEAN", SLACK)):
        fits = [o for o in priced if o["price"] >= o["low"] * (1 - short)]
        if fits:
            first = fits[0]["bet"]      # Surya's order: goals only when nothing else fits
            return grade, max((o for o in fits if o["bet"] == first), key=lambda o: o["price"] / o["low"])
    near = priced or [o for o in every if not o["price"] and o["low"] >= MIN_PRICE]
    return "SKIP", max(near, key=lambda o: (o["price"] or 0) / o["low"], default=None)

def stakes(ledger, bankroll):
    """-> (level from 1, or 0 when the bankroll is low, main share, small share, what the next level needs)."""
    done = [r for r in ledger if r["track"] == "pick" and r["status"] in paper.SETTLED]
    profit = sum(float(r["pnl"]) for r in done)
    clv = [float(r["clv"]) for r in done if r.get("clv")]
    beats = len(clv) >= 25 and sum(clv) > 0
    level = max(i for i, (need, *_) in enumerate(LEVELS) if not need or (len(done) >= need and profit > 0 and beats))
    if bankroll < LOW_BANKROLL:
        return 0, *SAFE, f"the bigger stakes return at ₹{LOW_BANKROLL:,}"
    if level + 1 == len(LEVELS):
        return level + 1, *LEVELS[level][1:], ""
    need, main, _ = LEVELS[level + 1]
    return level + 1, *LEVELS[level][1:], (
        f"{main:.0%} after {need} finished bets that are in profit and beat the closing price on average "
        f"(now {len(done)} finished, {profit:+.2f} units, {len(clv)} of at least 25 with a closing price)")

def tier(r):
    """Surya's ladder on Dafabet's prices: S, A, B, C, D, or "" without all three prices."""
    price = [float(r.get(k) or 0) for k in ("odds_h", "odds_d", "odds_a")]
    return classify_tier(*price)["tier"] if all(price) else ""

def half_time(r):
    """Lowest live prices at half-time for a tier S, A or B favourite -> (team, {state: {bet: price}}), or None."""
    if tier(r) not in ("S", "A", "B") or not fair_price(r):
        return None
    home, _, away = fair_price(r)
    p = max(home, away)
    if p >= 1:
        return None
    x = math.log(p / (1 - p))
    low = lambda a, b: math.ceil(100 * (1 + HALF_TIME_EV) * (1 + math.exp(-a - b * x)) - 1e-9) / 100
    return r["home"] if home >= away else r["away"], {s: {k: low(*w) for k, w in bet.items()} for s, bet in HALF_TIME.items()}

def card(slate, at, bankroll=3100, main=LEVELS[0][1], small=LEVELS[0][2]):
    """[(grade, bet, row, stake share)], bets first, then by chance."""
    rows = [(*choose(r), r) for r in slate if paper.iso(r["kickoff_utc"]) > at]
    order = {"BET": 0, "LEAN": 1, "SKIP": 2}
    rows.sort(key=lambda x: (order[x[0]], -(x[1]["p"] if x[1] else 0)))
    out, used, spent = [], {}, {}
    cap = min(DAY_CAP, max(0, 1 - FLOOR / bankroll)) if bankroll > 0 else 0
    for grade, o, r in rows:
        day = paper.iso(r["kickoff_utc"]).astimezone(paper.IST).date()
        share = 0
        if grade == "BET" and used.get(day, 0) < MAX_BETS:
            want = main if o["bet"] == "Win" and o["p"] >= 0.6 and r["league"] in CORE else small
            share = max(0, min(want, cap - spent.get(day, 0)))
            if share * bankroll < 10:       # not enough left for a real bet
                share = 0
            else:
                used[day], spent[day] = used.get(day, 0) + 1, spent.get(day, 0) + share
        out.append((grade, o, r, share))
    return out

def _checks(r, o):
    notes = []
    if o["bet"] == "Draw No Bet":
        notes.append("A draw returns the stake.")
    elif o["bet"] == "Goals" and (line := paper.goal_line(o["market"])) % 1 != 0.5:
        near = round(line) if line % 1 else int(line)
        what = "returns the stake" if line % 1 == 0 else "wins half" if (line % 1 == 0.75) == (o["selection"] == "O") else "loses half"
        notes.append(f"Exactly {near} goals {what}.")
    if r["league"] not in CORE:
        notes.append("Our tests don't cover this competition, so the stake is small.")
    elif o["bet"] != "Win":
        notes.append("We have no long test of this bet type yet, so the stake is small.")
    if r["league"] in CUPS:
        notes.append("Cup match: big clubs often rest players, so see the line-ups first.")
    if "CHECK NEWS" in (r.get("flags") or ""):
        notes.append("Recent results disagree with the odds: check team news.")
    return " ".join(notes)

def text(rows, bankroll, ledger, at):
    """The picks as Markdown."""
    level, main, small, after = stakes(ledger, bankroll)
    when = lambda r: f"{paper.iso(r['kickoff_utc']).astimezone(paper.IST):%a %d %b, %H:%M} IST"
    title = lambda r: f"{r['home']} v {r['away']}"
    by = {g: [x for x in rows if x[0] == g] for g in ("BET", "LEAN", "SKIP")}
    lines = ["# Today's picks", "", f"Made {at.astimezone(paper.IST):%a %d %b, %H:%M} IST from saved Dafabet prices, for a bankroll of ₹{bankroll:,.0f}.",
             "Check the price before you bet. If Dafabet now pays less than **don't take below**, leave it.", ""]
    lines += [f"**Stakes, {f'level {level} of {len(LEVELS)}' if level else 'low bankroll'}:** {main:.1%} on wins we rate 60% or more in the tested leagues, "
              f"{small:.1%} on other bets, at most {DAY_CAP:.0%} a day." + (f" Next: {after}." if after else ""), ""]
    lines += [f"## Bets ({len(by['BET'])})", ""]
    if not by["BET"]:
        lines += ["None at the saved prices. That is normal on some days.", ""]
    for n, (_, o, r, share) in enumerate(by["BET"], 1):
        stake = f"₹{math.floor(share * bankroll / 10 + 0.5 + 1e-9) * 10:,.0f}" if share else "none, the daily or floor limit is reached"
        group = f" · Tier {t}" if (t := tier(r)) else ""
        lines += [f"### {n}. {o['name']}", f"{title(r)} · {NAMES.get(r['league'], r['league'])}{group} · {when(r)}", "",
                  f"- **Dafabet price:** {o['price']:.2f}", f"- **Don't take below:** {o['low']:.2f}", f"- **Stake:** {stake}",
                  f"- **Why:** we make it {o['p']:.0%}, and the price only needs {1 / o['price']:.0%}."]
        lines += [f"- **Check:** {c}"] if (c := _checks(r, o)) else []
        lines.append("")
    if by["LEAN"]:
        lines += [f"## Leans ({len(by['LEAN'])}): likely, but the price is slightly short", "",
                  "No stake. Bet one only if Dafabet reaches the price in the last column.", "",
                  "| Match | Kickoff | Lean | Chance | Price now | Bet at |", "|---|---|---|---|---|---|"]
        lines += [f"| {title(r)} | {when(r)} | {o['name']} | {o['p']:.0%} | {o['price']:.2f} | {o['low']:.2f} |" for _, o, r, _ in by["LEAN"]] + [""]
    if by["SKIP"]:
        lines += [f"## Skip ({len(by['SKIP'])})", ""]
        for _, o, r, _ in by["SKIP"]:
            why = (f"nearest is {o['name']} at {o['low']:.2f} or higher (" + (f"now {o['price']:.2f})" if o["price"] else "no price saved)")
                   if o else "no usable price")
            lines.append(f"- {title(r)}, {when(r)}: {why}")
        lines.append("")
    live = [(r, h) for _, _, r, _ in rows if (h := half_time(r))]
    if live:
        live.sort(key=lambda x: x[0]["kickoff_utc"])
        lines += [f"## Favourites to watch at half-time ({len(live)})", "",
                  "For minutes 45 to 50, with no red card for the favourite. Take only these live prices or higher. History gives the chances, "
                  "but not the live prices of the time, so profit is not proven. Use the small stake.", "",
                  "| Favourite | Tier | Kickoff | 0-0: to win | 0-0: Draw No Bet | 0-1 down: win or draw | 0-1 down: to win |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {team} | {tier(r)} | {when(r)} | {h['level']['win']:.2f} | {h['level']['safe']:.2f} | {h['behind']['safe']:.2f} | {h['behind']['win']:.2f} |"
                  for r, (team, h) in live] + [""]
    lines += ["## How the picks are doing (on paper)", ""]
    for track, name in (("pick", "Bets"), ("lean", "Leans")):
        t = [r for r in ledger if r["track"] == track]
        done = [float(r["pnl"]) for r in t if r["status"] in paper.SETTLED]
        won = sum(r["status"] in ("won", "half won") for r in t)
        lines.append(f"- **{name}:** {won} won of {len(done)} finished, {sum(done):+.2f} units, {len(t) - len(done)} open"
                     + (" (too few to judge before 100)" if len(done) < 100 else ""))
    lines += ["", "A good price is not a sure win. In past seasons, wins picked by this rule came in about 67 times in 100, and the profit was"
              " too small to tell apart from luck."]
    return "\n".join(lines) + "\n"

def log(rows, ledger, at):
    """New ledger rows for bets and leans that are not logged yet. One per match."""
    key = lambda r: (r["league"], r["kickoff_utc"][:10], paper.norm(r["home"]), paper.norm(r["away"]))
    have = {key(r) for r in ledger if r["track"] in ("pick", "lean")}
    new = []
    for grade, o, r, _ in rows:
        free_score = r["league"] in CORE or r["league"] in LIVE_LEAGUES     # a lean is not worth a paid score request
        if grade == "SKIP" or key(r) in have or not r.get("event_id") or (grade == "LEAN" and not free_score):
            continue
        new.append({"track": "pick" if grade == "BET" else "lean", "event_id": r["event_id"], "market": o["market"],
                    "selection": o["selection"], "league": r["league"], "kickoff_utc": r["kickoff_utc"], "home": r["home"],
                    "away": r["away"], "created_utc": at.isoformat(timespec="seconds"), "odds": o["price"], "book": "dafabet",
                    "model_p": round(o["p"], 4), "market_p": "", "ev": round(o["value"], 4), "units": 1, "status": "open"})
    return new

def nightly(bankroll):
    at, slate, ledger = paper.now(), paper.read_slate(), paper.read_ledger()
    past = None
    if any(r["league"] in CORE for r in slate):
        try:
            past = forecast.history()       # all of it: the forecast learned form from every season a team has here
        except RuntimeError as err:
            print(f"[!] No recent form in the forecast: {err}")
    add_forecast(slate, past)
    paper.write_slate(slate)
    rows = card(slate, at, bankroll, *stakes(ledger, bankroll)[1:3])
    new = log(rows, ledger, at)
    if new:
        paper.write_ledger(ledger + new)
    page = text(rows, bankroll, ledger + new, at)
    (paper.DATA_DIR / "PICKS.md").write_text(page, encoding="utf-8")
    print(page)
    top = [(o, r) for grade, o, r, share in rows if share]
    if top:
        import star_board
        star_board.send("Today's picks", "\n".join(
            f"{o['name']} ({r['home']} v {r['away']}, {paper.iso(r['kickoff_utc']).astimezone(paper.IST):%d %b %H:%M}): "
            f"{o['price']:.2f}, not below {o['low']:.2f}" for o, r in top))

def show(bankroll):
    slate = paper.read_slate()
    if any(fair_price(r) and not r.get("f_h") for r in slate):
        add_forecast([r for r in slate if not r.get("f_h")])        # saved before the nightly job made forecasts
    at, ledger = paper.now(), paper.read_ledger()
    print(text(card(slate, at, bankroll, *stakes(ledger, bankroll)[1:3]), bankroll, ledger, at))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["nightly", "show"])
    ap.add_argument("--bankroll", type=float, default=3100)
    a = ap.parse_args()
    {"nightly": nightly, "show": show}[a.command](a.bankroll)

if __name__ == "__main__":
    main()
