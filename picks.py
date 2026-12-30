"""AI_DAFA 3 daily picks: at most one bet per match, in plain words.

  python picks.py nightly                     forecast the saved matches, log the picks on paper, write PICKS.md
  python picks.py show [--bankroll 2000]      print the picks again from the saved list (no odds requests)

No bet counts when Dafabet and Pinnacle disagree by more than paper.BOOK_GAP: one of the two prices is probably old.
BET   a win worth at least its price by the forecast (100%). Other bet types, and leagues outside the ten the
      forecast was tested on, must be worth 2% more than their price and get the small stake.
LEAN  the same, up to 2% short of that. Such wins about broke even in seven seasons, so they get no stake.
PLAN  opens the page and is the one to follow. It takes a good read a little under our price for ₹100 (Surya, 28 and 29 Dec 2026).
The chance is never raised to make a bet fit; only the price limit moves. Without a saved Dafabet price it says which price to take.
Stakes are fixed amounts by bankroll (bet_stake), the table in LADDER.md.
Both kinds are logged in the ledger ("pick" and "lean"), so the results show whether the rule works.
The page opens with FOOTBALL FIRST: the likeliest winners by the football model, which sees no prices. When it is much keener on a
team than the bookmakers are, the page says to find out why.
TICKETS follow: the likeliest bets, whatever their grade, to place at the price shown. One single for each group of kickoffs is the
main ticket, with one double a day as an extra. Only poor prices are left out. Their legs are logged as "likely".
"""
import argparse
import math
from datetime import timedelta

import comeback
import football
import forecast
import paper
import scoreboard
import typed
from core import CORE, LIVE_LEAGUES
from shortlist import classify_tier

MIN_PRICE, MAX_PRICE = 1.20, 2.20       # the range the win rule was tested in
MIN_CHANCE = 0.45
SLACK = 0.02                            # how far short of BET a LEAN may be
FLOOR = 1200                            # never stake below the floor
STAKES = [(3500, 200), (2000, 150), (0, 100)]       # bankroll above which a normal bet has this stake in rupees
SMALL_STAKE = 100                       # for a bet the plan takes below our full price
PLAN_CHANCE = {"Win": 0.55, "Draw No Bet": 0.70, "BTTS": 0.60, "Double Chance": 0.75}  # lowest chance in the plan; 70% with a refund is about a 50% win
UNDER, UNDER_SURE, SURE_WIN = 0.95, 0.92, 0.65      # price limit: 5% under full price, 8% for a win at 65% or more
TOP, BOTTOM, TOP_PRICES = 0.25, 0.75, (1.30, 1.45)  # top quarter at home v bottom quarter: 1,977 such past bets about broke even
SOON = timedelta(minutes=20)            # a match closer than this has no time left for a line-up check
PARLAY_CHANCE, TREBLE_CHANCE = 0.60, 0.80       # lowest chance of a leg, and of every leg before a third one is added
MIN_PLAYED, MIN_TABLE = 8, 10           # matches a team needs, and teams a league needs, before the quarters count
# Favourites of tiers S, A and B at half-time, fitted on 4,803 league matches from 2016 to 2026: log-odds = a + b * log-odds
# of the pre-match chance. "safe" is the win at 0-0 when a draw returns the stake, and win or draw at 0-1.
HALF_TIME = {"level": {"win": (-0.300, 0.782), "safe": (0.750, 1.023)}, "behind": {"win": (-1.419, 0.839), "safe": (-0.066, 0.713)}}
HALF_TIME_EV = 0.03
LEGS, LIKELY_CHANCE = 3, 0.60           # most legs in a ticket (Surya's limit), lowest chance for a leg
LEG_PRICE = 1.17                        # Surya's lowest price for any ticket leg; shorter favourites go on the live list
LIVE_MINUTE = 30                        # the live list prices a favourite that has not scored, or is behind, at this minute
BEST = 0.75                             # lowest chance for the bet of the day: 932 such past bets, one a day at most, won 81%, at a 2% loss
SURE = 0.80                             # marked in the lists: 552 such past bets at 1.20 or higher won 80%, at a 3% loss
FAIR_VALUE = 0.96                       # a price worth less than this is poor: doubles lost 4 per 100 without this rule, 3 with it
DROP_VALUE = 0.94                       # a leg may still drop to this between the page and the bet
FOOTBALL_ROWS = 10                      # most matches in the football-first list
GROUPS = ((19 * 60, "Early", "before 19:00"), (22 * 60 + 30, "Mid", "19:00 to 22:30"), (30 * 60, "Late", "from 22:30"))    # IST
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

def add_football(slate, model):
    """Fill own_h, own_d, own_a where the football model knows both teams."""
    for r in slate:
        ids = [model.find(r[k], r["league"]) for k in ("home", "away")]
        if None not in ids and (p := model.chances(*ids, r["league"])):
            r["own_h"], r["own_d"], r["own_a"] = (round(v, 4) for v in p)

def own(r):
    """The football model's chances for a slate row, or None."""
    return [float(r[k]) for k in ("own_h", "own_d", "own_a")] if r.get("own_h") else None

def own_chance(r, o):
    """The football model's chance of this bet, or None for goals and BTTS, which it doesn't rate."""
    if not (p := own(r)):
        return None
    h, d, a = p
    return {"H": h / (h + a) if o["bet"] == "Draw No Bet" else h, "A": a / (h + a) if o["bet"] == "Draw No Bet" else a,
            "1X": h + d, "X2": a + d}.get(o["selection"])

def too_keen(r):
    """The team the football model likes far more than the bookmakers do, or None."""
    if not own(r) or not fair_price(r):
        return None
    side = football.warning(own(r), fair_price(r))
    return None if side is None else r["home"] if side == 0 else r["away"]

def strength(p):
    return next((name for name, low in (("Strong", 0.65), ("Good", 0.55), ("Risky", 0.45)) if p >= low), None)

def football_text(slate, at, title, when):
    """Likeliest winners by the football model, without prices."""
    rows = [(max(p[0], p[2]), r) for r in slate if (p := own(r)) and paper.iso(r["kickoff_utc"]) > at]
    doubted = lambda r: too_keen(r) in (r["home"], r["away"])
    rows = sorted((x for x in rows if strength(x[0])), key=lambda x: (doubted(x[1]), -x[0]))[:FOOTBALL_ROWS]
    lines = ["## Football first: likeliest winners", ""]
    if not rows:
        return lines + ["None: the football model doesn't know these teams, or no team stands out. Research them by hand.", ""]
    lines += ["From results, goals and shots only. No odds are used here.", "",
              "| Team to win | Match | Kickoff | Chance | Strength |", "|---|---|---|---|---|"]
    for p, r in rows:
        team = r["home"] if float(r["own_h"]) == p else r["away"]
        lines.append(f"| **{team}** | {title(r)} | {when(r)} | {p:.0%} | {'Check first' if doubted(r) else strength(p)} |")
    odd = [r for _, r in rows if doubted(r)]
    return lines + [""] + [f"- **Warning, {too_keen(r)}:** the bookmakers rate them much lower. In past matches like this the bookmakers were right more often, "
                           "so look for injuries, resting players or a bad draw before betting." for r in odd] + ([""] if odd else [])

def ready(slate):
    """Add the forecast to rows saved before the nightly job made one."""
    if missing := [r for r in slate if fair_price(r) and not r.get("f_h")]:
        add_forecast(missing)

def options(r):
    """paper.options() with the forecast's chances and this module's lowest price for a win. No draws, no "either team"."""
    if not r.get("f_h"):
        return []
    out = [o for o in paper.options({**r, "p_h": r["f_h"], "p_d": r["f_d"], "p_a": r["f_a"]}) if o["selection"] not in ("D", "12")]
    for o in out:
        if o["bet"] == "Win" and r["league"] in CORE:
            o["low"] = math.ceil(100 / o["p"] - 1e-9) / 100
    return out

def bets(r):
    """Every bet on this match with its lowest price for BET, best type first."""
    return sorted((o for o in options(r) if o["tested"] and o["p"] >= MIN_CHANCE), key=lambda o: paper.BETS.index(o["bet"]))

def choose(r):
    """-> (grade, bet) with grade BET, LEAN or SKIP. For SKIP the bet is the one closest to its lowest price, or None."""
    every = bets(r)
    priced = [o for o in every if o["price"] and o["gap"] <= paper.BOOK_GAP and MIN_PRICE <= o["price"] <= MAX_PRICE]
    for grade, short in (("BET", 0), ("LEAN", SLACK)):
        fits = [o for o in priced if o["price"] >= o["low"] * (1 - short)]
        if fits:
            first = fits[0]["bet"]      # Surya's order: goals only when nothing else fits
            return grade, max((o for o in fits if o["bet"] == first), key=lambda o: o["price"] / o["low"])
    if not priced and (odd := [o for o in every if o["gap"] > paper.BOOK_GAP and o["price"] >= o["low"]]):
        return "SKIP", odd[0]
    near = priced or [o for o in every if not o["price"] and o["low"] >= MIN_PRICE]
    return "SKIP", max(near, key=lambda o: (o["price"] or 0) / o["low"], default=None)

def bet_stake(bankroll):
    """Rupees for a normal bet: Claude's table, agreed with Surya on 27 Dec 2026. 0 near the floor."""
    return next(s for low, s in STAKES if bankroll >= low) if bankroll - FLOOR >= SMALL_STAKE else 0

def add_table(slate, past):
    """Fill rank_h and rank_a: 0 for the best team of its league this season by points a match, 1 for the worst."""
    for league in {r["league"] for r in slate} & set(past.league):
        d = past[past.league == league]
        d = d[d.season == d.season.max()]
        got = {}
        for g in d.itertuples():
            for team, x, y in ((g.home, g.hg, g.ag), (g.away, g.ag, g.hg)):
                got.setdefault(team, []).append(3 if x > y else x == y)
        table = sorted((t for t in got if len(got[t]) >= MIN_PLAYED), key=lambda t: -sum(got[t]) / len(got[t]))
        if len(table) >= MIN_TABLE:
            rank = {t: round(i / (len(table) - 1), 3) for i, t in enumerate(table)}
            for r in slate:
                if r["league"] == league:
                    r["rank_h"], r["rank_a"] = rank.get(r["home"], ""), rank.get(r["away"], "")

def _bottom(r, o):
    """True when the bet backs a team from the bottom quarter of its table."""
    rank = {"H": "rank_h", "1X": "rank_h", "A": "rank_a", "X2": "rank_a"}.get(o["selection"])
    return bool(rank) and float(r.get(rank) or 0) >= BOTTOM

def top_v_bottom(r):
    """True for a top-quarter team at home to a bottom-quarter team."""
    return r.get("rank_h") not in (None, "") and float(r["rank_h"]) <= TOP and float(r.get("rank_a") or 0) >= BOTTOM

def plan(r):
    """(what, bet, full price, lowest price) for one match, or None. The chance is ours; only the price limit is relaxed.
    "full": at our price or better. "small": a little under it, ₹100. "look": no saved Dafabet price, so compare by hand. "low": too cheap."""
    every = options(r)
    if short(r) or any(o["gap"] > paper.BOOK_GAP for o in every):
        return None
    out, priced = [], any(o["price"] for o in every)
    grade, best = choose(r)
    for o in every:
        good = o["tested"] and o["p"] >= PLAN_CHANCE.get(o["bet"], 1)
        bet = grade == "BET" and (o["market"], o["selection"]) == (best["market"], best["selection"])
        if not (good or bet) or _bottom(r, o):
            continue
        up = lambda share: math.ceil(100 * share / o["p"] - 1e-9) / 100
        full, low = up(1), max(LEG_PRICE, up(UNDER_SURE if o["bet"] == "Win" and o["p"] >= SURE_WIN else UNDER))
        if full < LEG_PRICE:
            continue
        if o["selection"] == "H" and o["bet"] == "Win" and top_v_bottom(r) and TOP_PRICES[0] <= o["price"] <= TOP_PRICES[1]:
            low = min(low, o["price"])
        if not o["price"]:
            if priced or o["bet"] == "Double Chance":       # nearly every favourite has a Double Chance, so it needs a price
                continue
            what = "look"
        else:
            what = "full" if o["price"] >= full else "small" if o["price"] >= low else "low"
        out.append((what, o, full, low))
    order = ("full", "small", "look", "low")
    return min(out, key=lambda x: (x[1]["bet"] == "Goals", order.index(x[0]), paper.BETS.index(x[1]["bet"])), default=None)

def old_price(r):
    """When a stopped feed last had Dafabet's prices for this match, or None."""
    flag = next((f for f in (r.get("flags") or "").split(" | ") if f.startswith(paper.OLD_PRICE)), None)
    return paper.iso(flag[len(paper.OLD_PRICE):].strip()) if flag else None

def plan_line(r):
    """The plan for one match in a line, for the tier list."""
    p = plan(r)
    if not p:
        return f"SKIP: {dropped(r)}."  if short(r) or any(o["gap"] > paper.BOOK_GAP for o in bets(r)) else "SKIP: no bet type is strong enough."
    what, o, full, low = p
    now = f", now {o['price']:.2f}" if o["price"] else ""
    word = {"full": "PLACE", "small": "PLACE SMALL", "look": "LOOK", "low": "TOO CHEAP"}[what]
    return f"{word}: {o['name']}, {o['p']:.0%}{now}. Normal stake from {full:.2f}, small from {low:.2f}."

def _planned(slate, at):
    """[(row, what, bet, full, low)] for matches with time left for a line-up check, likeliest first."""
    return sorted(((r, *p) for r in slate if paper.iso(r["kickoff_utc"]) > at + SOON and (p := plan(r))), key=lambda x: -x[2]["p"])

def plan_text(slate, at, bankroll, title, when):
    """The plan as Markdown: what to place, what to compare by hand, what is too cheap."""
    normal = bet_stake(bankroll)
    small = min(normal, SMALL_STAKE)
    found = _planned(slate, at)
    of = lambda *kinds: [x for x in found if x[1] in kinds]
    model = lambda r, o: f"{x:.0%}" if (x := own_chance(r, o)) else "-"
    lines = ["## Plan: single bets", "",
             f"Normal bet ₹{normal}. A good read a little under our price ₹{small}." if normal else "No stakes: the bankroll is at its floor.",
             "Likeliest first. **Line-ups are not known yet.** Check them about an hour before kickoff, and skip the bet if a key player of our team is missing.", ""]
    if place := of("full", "small"):
        lines += ["| Tier | Kickoff | Match | Bet | Our chance | Football model | Dafabet | Stake | Not below |", "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {tier(r)} | {when(r)} | {title(r)} | **{o['name']}** | {o['p']:.0%} | {model(r, o)} | {o['price']:.2f} | ₹{normal if what == 'full' else small} | {low:.2f} |"
                  for r, what, o, full, low in place] + [""]
    if look := of("look"):
        lines += ["### No Dafabet price: compare on your screen", "",
                  f"| Tier | Kickoff | Match | Bet | Our chance | Football model | ₹{normal} from | ₹{small} from |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {tier(r)} | {when(r)} | {title(r)} | **{o['name']}** | {o['p']:.0%} | {model(r, o)} | {full:.2f} | {low:.2f} |" for r, _, o, full, low in look]
        lines += ["", "Below the last price: skip. Far above the first one: check the news before you bet, because something may have changed.", ""]
    for r, what, o, *_ in place + look:
        if what == "look" and o["bet"] == "Win" and o["selection"] == "H" and top_v_bottom(r):
            lines.append(f"- **{title(r)}:** top team at home to a bottom team, so ₹{small} is also fine at {TOP_PRICES[0]:.2f} to {TOP_PRICES[1]:.2f}.")
        if (team := too_keen(r)) and team not in o["name"] and o["bet"] != "BTTS":
            lines.append(f"- **{title(r)}:** our football model likes {team} much more than the bookmakers do. Check the news first.")
        if c := _checks(r, o).replace("A draw returns the stake.", "").strip():
            lines.append(f"- **{title(r)}:** {c}")
    if lines[-1]:
        lines.append("")
    if cheap := [x for x in of("low") if x[2]["bet"] == "Win"]:
        lines += ["### Too cheap now, maybe live", ""]
        lines += [f"- {o['name']} ({title(r)}, {when(r)}): now {o['price']:.2f}, needs {low:.2f}. If 0-0 at half-time, take it from {level_price(o['p']):.2f}."
                  for r, _, o, full, low in cheap] + [""]
    if odd := [r for r in slate if paper.iso(r["kickoff_utc"]) > at + SOON and not short(r) and any(o["gap"] > paper.BOOK_GAP for o in bets(r))]:
        lines += ["### No bet until you know why", ""] + [f"- {title(r)}, {when(r)}: {dropped(r)}." for r in odd] + [""]
    if not found:
        lines += ["Nothing good enough today. Skipping is fine.", ""]
    if place or look:
        lines += ["Win bets like these lost about ₹2 to ₹3 per ₹100 in past seasons, whether at our full price or a little under it. No profit is proven.", ""]
    if late := [title(r) for r in slate if at < paper.iso(r["kickoff_utc"]) <= at + SOON]:
        lines += [f"Left out, too close to kickoff for a line-up check: {', '.join(late)}.", ""]
    return lines

def parlay_legs(slate, at):
    """[(group, legs)]: the plan's two likeliest winners in each group of kickoffs, a third only when all three are at TREBLE_CHANCE."""
    pool = {}
    for x in _planned(slate, at):
        if x[1] != "low" and x[2]["p"] >= PARLAY_CHANCE and x[2]["selection"] in ("H", "A"):      # a team, not BTTS
            pool.setdefault(group(x[0]), []).append(x)
    for legs in pool.values():
        legs.sort(key=lambda x: -float(x[0]["f_h" if x[2]["selection"] == "H" else "f_a"]))
    return [(g, legs[:3] if len(legs) > 2 and all(x[2]["p"] >= TREBLE_CHANCE for x in legs[:3]) else legs[:2])
            for g, legs in sorted(pool.items()) if len(legs) > 1]

def parlay_text(slate, at, bankroll, title):
    """Parlays of the strongest teams as Markdown."""
    lines = ["## Parlays: the strongest teams together", ""]
    if not (found := parlay_legs(slate, at)):
        return lines + [f"None: no group of kickoffs has two bets at {PARLAY_CHANCE:.0%} or more on a team.", ""]
    stake = min(bet_stake(bankroll), SMALL_STAKE)
    lines += [f"Two legs, ₹{stake} each. A team goes in a parlay or in a single, not both. Drop a leg if a key player is missing.", "",
              "| Kickoffs | Legs | All win | Price now | Not below |", "|---|---|---|---|---|"]
    for (day, i), legs in found:
        p, low = math.prod(o["p"] for _, _, o, *_ in legs), math.prod(x[4] for x in legs)
        price = math.prod(o["price"] for _, _, o, *_ in legs)
        lines.append(f"| {GROUPS[i][1]}, {day:%a %d %b} | {' + '.join(f'**{o['name']}**' for _, _, o, *_ in legs)} | {p:.0%} | {f'{price:.2f}' if price else 'see screen'} | {low:.2f} |")
    return lines + ["", "\"Not below\" is the two prices multiplied. If a Draw No Bet leg is a draw, only the other leg counts. Past doubles by kickoff group lost about ₹3 per ₹100.", ""]

def tier(r):
    """Surya's ladder on Dafabet's prices, or on Pinnacle's fair ones when Dafabet lacks any: S, A, B, C, D, or "" without either."""
    price = [float(r.get(k) or 0) for k in ("odds_h", "odds_d", "odds_a")]
    if not all(price) and (fair := fair_price(r)) and all(fair):
        price = [1 / p for p in fair]
    return classify_tier(*price)["tier"] if all(price) else ""

def level_price(p):
    """Lowest live price for a win at 0-0 at half-time, from the chance before kickoff."""
    a, b = HALF_TIME["level"]["win"]
    return math.ceil(100 * (1 + HALF_TIME_EV) * (1 + math.exp(-a - b * math.log(p / (1 - p)))) - 1e-9) / 100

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

def card(slate, at, bankroll=paper.EXAMPLE_BANKROLL):
    """[(grade, bet, row, stake in rupees)], bets first, then by chance."""
    rows = [(*choose(r), r) for r in slate if paper.iso(r["kickoff_utc"]) > at]
    order = {"BET": 0, "LEAN": 1, "SKIP": 2}
    rows.sort(key=lambda x: (order[x[0]], -(x[1]["p"] if x[1] else 0)))
    return [(grade, o, r, bet_stake(bankroll) if grade == "BET" else 0) for grade, o, r in rows]

def _mark(o):
    return " (80%+ pick)" if o["p"] >= SURE else ""

def worth(o):
    """What a stake of 1 returns on average by the forecast."""
    return 1 + o["value"]

def verdict(o):
    return "good" if o["price"] >= o["low"] else "fair" if worth(o) >= FAIR_VALUE else "poor"

def group(r):
    """(day, index in GROUPS) by kickoff in IST. After midnight, until 6:00, it still counts as the evening before."""
    t = paper.iso(r["kickoff_utc"]).astimezone(paper.IST)
    minute, day = t.hour * 60 + t.minute, t.date()
    if minute < 6 * 60:
        minute, day = minute + 24 * 60, day - timedelta(days=1)
    return day, next(i for i, (end, *_) in enumerate(GROUPS) if minute < end)

def short(r):
    """The side ("H" or "A") of a favourite too short for a ticket, or None."""
    price = {s: float(r.get(k) or 0) for s, k in (("H", "odds_h"), ("A", "odds_a"))}
    if not any(price.values()) and (fair := fair_price(r)):     # a bookmaker pays less than the fair price
        price = {"H": 1 / max(fair[0], 1e-9), "A": 1 / max(fair[2], 1e-9)}
    return next((s for s, p in price.items() if 1 < p < LEG_PRICE), None)

def live_prices(r):
    """Lowest live prices for a favourite under LEG_PRICE -> dict, or None without a Pinnacle price.
    "level" is a win at 0-0 at LIVE_MINUTE, "half" the same at half-time, "safe" and "behind" are win or draw and win at 0-1."""
    import live_check
    import live_model
    side, fair = short(r), comeback.favourite(r)
    if not side or not fair or fair[0] != side:
        return None
    team = lambda name: {"name": name, "g": 0, "red": 0, "sh": 0, "sot": 0, "crn": 0}
    def low(bet, minute, goals=0):
        m = {"min": minute, "H": team(r["home"]), "A": team(r["away"])}
        m["A" if side == "H" else "H"]["g"] = goals
        shares = live_check.chances(m, [*fair_price(r), 2.5, fair[1][2]], live_model.load(), shots=False)
        return max(LEG_PRICE, comeback.lowest(shares[("home" if side == "H" else "away") + bet][0]))
    return {"team": r["home" if side == "H" else "away"], "now": float(r["odds_h" if side == "H" else "odds_a"] or 1 / fair_price(r)[0 if side == "H" else 2]), "level": low("", LIVE_MINUTE),
            "half": low("", 45), "safe": low("-dc", LIVE_MINUTE, 1), "behind": low("", LIVE_MINUTE, 1)}

def live_text(rows, title, when):
    """The favourites that are too short before kickoff, with the live prices that make them worth a bet."""
    if not rows:
        return []
    lines = [f"## Keep for live: favourites under {LEG_PRICE:.2f} ({len(rows)})", "",
             "Too short before kickoff. Bet live only if they haven't scored and the price has risen, or if the other team scores first. "
             "Take these prices or higher, and skip it if the favourite has a red card.", "",
             f"| Favourite | Match | Kickoff | Now, about | 0-0 at {LIVE_MINUTE}': to win | 0-0 at half-time: to win | 0-1 at {LIVE_MINUTE}': win or draw | 0-1 at {LIVE_MINUTE}': to win |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| **{p['team']}** | {title(r)} | {when(r)} | {p['now']:.2f} | {p['level']:.2f} | {p['half']:.2f} | {p['safe']:.2f} | {p['behind']:.2f} |" for r, p in rows]
    lines += [""] + [f"- **{p['team']}:** Dafabet and Pinnacle disagree on another bet here, so check the line-ups and news first." for r, p in rows
                     if any(o["gap"] > paper.BOOK_GAP for o in bets(r))]
    return lines + ["", "Each price is 3% above break-even by the live model. Old live prices don't exist, so profit is not tested.", ""]

def leg(r):
    """The likeliest bet on this match without a poor price, or None. Goals only if nothing else fits.
    A match where the two bookmakers disagree on any bet is left out, because news may be behind it.
    So is one with a favourite under LEG_PRICE, which waits on the live list."""
    every = bets(r)
    if short(r):
        return None
    if any(o["gap"] > paper.BOOK_GAP for o in every):
        return None
    fits = [o for o in every if o["price"] >= LEG_PRICE and o["p"] >= LIKELY_CHANCE and verdict(o) != "poor"]
    fits = [o for o in fits if o["bet"] != "Goals"] or fits
    return max(fits, key=lambda o: o["p"], default=None)

def fitting(r):
    """The likeliest option of every bet type that may be bet on this match, in Surya's order, or [].
    The same rules as leg(), but all five types, no limit on matches, and BTTS also from our own estimate."""
    if short(r) or any(o["gap"] > paper.BOOK_GAP for o in bets(r)):
        return []
    out = {}
    for o in sorted(options(r), key=lambda o: paper.BETS.index(o["bet"])):
        if o["gap"] <= paper.BOOK_GAP and o["price"] >= LEG_PRICE and o["p"] >= LIKELY_CHANCE and verdict(o) != "poor" and (o["bet"] not in out or o["p"] > out[o["bet"]]["p"]):
            out[o["bet"]] = o
    return list(out.values())

def dropped(r):
    """Why no bet type fits this match."""
    if side := short(r):
        return f"{r['home' if side == 'H' else 'away']} is under {LEG_PRICE:.2f}, only for live"
    if odd := max((o for o in bets(r) if o["gap"] > paper.BOOK_GAP), key=lambda o: o["gap"], default=None):
        return f"Dafabet and Pinnacle disagree by {100 * odd['gap']:.0f} points on {odd['name']}, so check the news first"
    every = options(r)
    priced = [o for o in every if o["price"]]
    if not priced:
        return "no Dafabet price saved" if every else "no usable price"
    likely_ones = [o for o in priced if o["p"] >= LIKELY_CHANCE]
    if not likely_ones:
        return f"no bet with a saved price reaches {LIKELY_CHANCE:.0%}"
    long_enough = [o for o in likely_ones if o["price"] >= LEG_PRICE]
    if not long_enough:
        return f"every likely bet is under {LEG_PRICE:.2f}"
    o = max(long_enough, key=worth)
    return f"prices are poor. Closest: {o['name']} at {o['price']:.2f}, we make it {o['p']:.0%}"

def full_text(slate, title, when):
    """Every match of the list: the bet types that fit, then the others with the reason."""
    slate = sorted(slate, key=lambda r: r["kickoff_utc"])
    fits = [(r, x) for r in slate if (x := fitting(r))]
    rest = [r for r in slate if not fitting(r)]
    lines = [f"## All matches where a bet type fits ({len(fits)} of {len(slate)} checked)", "",
             f"Win, Draw No Bet, BTTS, Double Chance and goals, at {LIKELY_CHANCE:.0%} or more and {LEG_PRICE:.2f} or higher, without a poor price. "
             "The tickets above show only the likeliest three of each group. This is where the research starts, not a list to bet as it is.", ""]
    if fits:
        lines += ["| Kickoff | Match | League | Bets that fit |", "|---|---|---|---|"]
        lines += [f"| {when(r)} | {title(r)} | {NAMES.get(r['league'], r['league'])} | "
                  + "; ".join(f"{o['name']} {o['p']:.0%}{'' if o['tested'] else ' (our estimate)'} at {o['price']:.2f}{' as Asian Handicap ' + o['slip'] if o.get('slip') else ''}" for o in x) + " |" for r, x in fits]
    else:
        lines.append("None today.")
    if rest:
        lines += ["", f"## Left out, and why ({len(rest)})", ""] + [f"- {title(r)}, {when(r)}: {dropped(r)}." for r in rest]
    return lines + [""]

def likely(slate, at):
    """[(bet, row)]: the ticket legs. At most LEGS for each group of kickoffs, groups in time order, best chances first."""
    legs = [(o, r) for r in slate if paper.iso(r["kickoff_utc"]) > at and (o := leg(r))]
    out = []
    for when in sorted({group(r) for _, r in legs}):
        out += sorted((x for x in legs if group(x[1]) == when), key=lambda x: -x[0]["p"])[:LEGS]
    return out

def still_fine(o):
    """The price a leg may drop to before it should be left out."""
    low = (DROP_VALUE - o["refund"]) / ((1 - o["refund"]) * o["p"])
    return min(o["price"], max(LEG_PRICE, math.ceil(100 * low - 1e-9) / 100))

def _ticket(legs, stake):
    """What a ticket pays, how often it wins and what it costs on average."""
    price, p, back = (math.prod(f(o) for o, _ in legs) for f in (lambda o: o["price"], lambda o: o["p"], worth))
    pays = f", ₹{stake} returns about ₹{stake * price:,.0f}" if stake else ""
    result = round(100 * (back - 1))
    average = f"{'makes' if result > 0 else 'loses'} ₹{abs(result)} per ₹100" if result else "breaks even"
    return f"pays {price:.2f}{pays}. Wins about {100 * p:.0f} times in 100. On average it {average} by our forecast."

def best_doubles(found):
    """{day: group index} of the likeliest double of each day."""
    best = {}
    for day, i in dict.fromkeys(group(r) for _, r in found):
        p = [o["p"] for o, r in found if group(r) == (day, i)][:2]
        if len(p) == 2 and math.prod(p) > best.get(day, (0,))[0]:
            best[day] = math.prod(p), i
    return {day: i for day, (_, i) in best.items()}

def best_bets(found):
    """{day: (bet, row)}: the likeliest leg of each day, if it reaches BEST."""
    out = {}
    for o, r in found:
        day = group(r)[0]
        if o["p"] >= BEST and (day not in out or o["p"] > out[day][0]["p"]):
            out[day] = o, r
    return out

def best_text(found, title, when):
    """The one bet to place when only one is placed."""
    best, days = best_bets(found), sorted({group(r)[0] for _, r in found})
    if not days:
        return []
    lines = ["## Bet of the day", ""]
    for day in days:
        if day not in best:
            lines.append(f"- **{day:%a %d %b}: none.** No bet reaches {BEST:.0%}, so the tickets below are riskier than usual.")
            continue
        o, r = best[day]
        lines.append(f"- **{day:%a %d %b}: {o['name']}** at {o['price']:.2f} ({title(r)}, {when(r)}). We make it {o['p']:.0%}."
                     + (f" {c}" if (c := _checks(r, o)) else "") + ("" if r["league"] in CORE else " Our long test doesn't cover this competition."))
    return lines + ["", f"If you place only one bet, make it this one. In past seasons one bet a day at {BEST:.0%} or more won 81 times in 100, against 78 for "
                    "the day's likeliest bet without that limit. It still lost about ₹2 per ₹100, because the prices are short.", ""]

def tickets_text(found, title, stake):
    """The tickets as Markdown. stake is in rupees for one ticket, 0 at the bankroll floor."""
    lines = ["## Tickets to place", "", "The likeliest winners, grouped by kickoff. Place them at about these prices; there is nothing to wait for. "
             "The **single** is the main ticket. The double is an extra, one a day at most.", ""]
    if not found:
        return lines + [f"None: no bet has a chance of {LIKELY_CHANCE:.0%} or more at a reasonable price.", ""]
    lines += [f"Suggested stake: ₹{stake} for each ticket. Stake a match once, here or in the plan." if stake else
              "Suggested stake: none, the bankroll is at its floor.", ""]
    doubles = best_doubles(found)
    for day, i in dict.fromkeys(group(r) for _, r in found):
        legs = [x for x in found if group(x[1]) == (day, i)]
        lines += [f"### {GROUPS[i][1]} games, {day:%a %d %b} ({GROUPS[i][2]} IST)", "",
                  "| Leg | Bet | Match | Kickoff | Our chance | Football model | Price | Fine down to |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {n} | **{o['name']}** | {title(r)} | {paper.iso(r['kickoff_utc']).astimezone(paper.IST):%H:%M} | {o['p']:.0%}{_mark(o)} | "
                  f"{f'{x:.0%}' if (x := own_chance(r, o)) else '-'} | {o['price']:.2f} | {still_fine(o):.2f} |" for n, (o, r) in enumerate(legs, 1)] + [""]
        lines.append(f"- **Single, leg 1 (our pick):** {_ticket(legs[:1], stake)}")
        if doubles.get(day) == i:
            lines.append(f"- **Double, legs 1 + 2 (extra, the only one today):** {_ticket(legs[:2], stake)}")
            if len(legs) > 2:
                lines.append(f"- **Treble, all three (fun money only):** {_ticket(legs, 0)}")
        checks = {}
        for n, (o, r) in enumerate(legs, 1):
            if c := _checks(r, o):
                checks.setdefault(c, []).append(str(n))
        lines += [f"- **Check, leg{'s' if len(n) > 1 else ''} {' and '.join(n)}:** {c}" for c, n in checks.items()] + [""]
    return lines + ["If a price is below **fine down to**, leave that leg out. If a Draw No Bet leg ends in a draw, it drops out and the other legs still count. In past seasons singles like these won 78 times in 100, doubles 60 and trebles 44, "
                    "and each lost a little on average: about ₹3, ₹3 and ₹7 per ₹100. So nothing here is sure, and no profit is proven.", ""]

def place_as(r, o):
    """How to place a bet that pays more as an Asian Handicap, or ""."""
    if not o.get("slip"):
        return ""
    team = r["home"] if o["selection"] in ("H", "1X") else r["away"]
    usual = f" instead of {o['usual']:.2f} as {o['bet']}" if o["usual"] else ""
    return f"Place it as Asian Handicap {o['slip']} on {team}: the same bet, but it pays {o['price']:.2f}{usual}. Before kickoff only."

def _checks(r, o):
    notes = [x for x in [place_as(r, o)] if x]
    if o["bet"] == "Draw No Bet":
        notes.append("A draw returns the stake.")
    elif o["bet"] == "Goals" and (line := paper.goal_line(o["market"])) % 1 != 0.5:
        near = round(line) if line % 1 else int(line)
        what = "returns the stake" if line % 1 == 0 else "wins half" if (line % 1 == 0.75) == (o["selection"] == "O") else "loses half"
        notes.append(f"Exactly {near} goals {what}.")
    if r["league"] in CUPS:
        notes.append("Cup match: big clubs often rest players, so see the line-ups first.")
    if "CHECK NEWS" in (r.get("flags") or ""):
        notes.append("Recent results disagree with the odds: check team news.")
    return " ".join(notes)

def why_not(o):
    """Why a match is a SKIP."""
    if not o:
        return "no usable price"
    if o["gap"] > paper.BOOK_GAP:
        return (f"check news: {o['name']} looks good at {o['price']:.2f}, but Dafabet and Pinnacle disagree by {100 * o['gap']:.0f} points, "
                "so one price may be out of date")
    if not o["price"]:
        return f"no Dafabet price saved. {o['name']} is worth it from {o['low']:.2f}"
    return "no bet at a good enough price"

def advice(r, stake=None, bankroll=0):
    """(grade, plain words) for one match, in line with Today's picks. Used by paper.py today and shortlist.py.
    PLAN is a good read the plan takes, or would take at the price it names. LIKELY is a match that can be a ticket leg but is not a BET. LIVE is a favourite under LEG_PRICE."""
    grade, o = choose(r)
    if grade != "BET":
        what, bet, full, low = plan(r) or ("", None, 0, 0)
        if what in ("full", "small"):
            pay = "" if stake is None else f" Stake ₹{bet_stake(bankroll) if what == 'full' else min(bet_stake(bankroll), SMALL_STAKE)}."
            return "PLAN", f"{bet['name']} at {bet['price']:.2f}, not below {low:.2f} (we make it {bet['p']:.0%}).{pay}" + (f" {c}" if (c := _checks(r, bet)) else "")
        if what == "look":
            return "PLAN", f"no Dafabet price saved. {bet['name']} (we make it {bet['p']:.0%}): normal bet from {full:.2f}, small bet from {low:.2f}."
        if o := leg(r):
            return "LIKELY", f"{o['name']} at {o['price']:.2f}, we make it {o['p']:.0%}. Good enough for a ticket: Today's picks shows which ones to place."\
                + (f" {x}" if (x := place_as(r, o)) else "")
        if p := live_prices(r):
            return "LIVE", (f"{p['team']} at {p['now']:.2f} is too short before kickoff. Live, take the win at 0-0 from {p['level']:.2f} at {LIVE_MINUTE}' or {p['half']:.2f} "
                            f"at half-time, or win or draw from {p['safe']:.2f} if they are 0-1 down at {LIVE_MINUTE}'.")
        return "SKIP", (why_not(choose(r)[1]) if grade == "SKIP" else "the price is slightly short") + "."
    chance = f"we make it {o['p']:.0%}, now {o['price']:.2f}"
    pay = "" if stake is None else f" Suggested stake ₹{stake}." if stake else " No stake: the bankroll is at its floor."
    checks = _checks(r, o)
    return grade, f"{o['name']}, not below {o['low']:.2f} ({chance}).{pay}" + (f" {checks}" if checks else "")

def lowest_prices(r):
    """Each bet type in brief, likeliest side: our price (100 / chance, as in the plan), then the saved price."""
    out, every = [], options(r)
    for bet in paper.BETS:
        side = [o for o in every if o["bet"] == bet]
        if not side:
            out.append(f"{bet}: no fair price")
            continue
        many = bet == "Goals" and any(o["price"] for o in side)     # many lines: the one nearest its lowest price
        o = max(side, key=lambda o: o["price"] / o["low"] if many else o["p"])
        saved = f"now {o['price']:.2f}{' as Asian Handicap ' + o['slip'] if o.get('slip') else ''}" if o["price"] else "no price saved"
        out.append(f"{o['name']} {math.ceil(100 / o['p'] - 1e-9) / 100:.2f} ({saved}{'' if o['tested'] else ', our estimate'})")
    return " | ".join(out)

def print_advice(slate, at, bankroll):
    """Every match with the grade, lowest price and stake of Today's picks."""
    ready(slate)
    rows = card(slate, at, bankroll)
    said = [(advice(r, stake, bankroll), r) for *_, r, stake in rows]
    count = lambda g: sum(a[0] == g for a, _ in said)
    print(f"\n=== WHAT TO DO ({count('BET')} BET | {count('PLAN')} PLAN | {count('LIKELY')} LIKELY | {count('LIVE')} LIVE | {count('SKIP')} SKIP), the same rules as Today's picks ===")
    print("PLAN: a good read, with the lowest price to take. Line-ups still have to be checked.")
    print("LIKELY: a probable winner for a single, double or treble. Today's picks shows the tickets to place.")
    print(f"LIVE: a favourite under {LEG_PRICE:.2f}, only for a live bet once the price has risen.")
    print("BET: the price is good as well. Check it on Dafabet first and don't take less than the lowest price shown.")
    print("'Lowest prices' are for live betting. Before kickoff there is nothing to wait for.")
    for (grade, words), r in said:
        print(f"\n{grade}: {r['home']} v {r['away']} ({r['league']}, {paper.iso(r['kickoff_utc']).astimezone(paper.IST):%d %b %H:%M} IST)"
              f"\n   {words}\n   Lowest prices: {lowest_prices(r)}")
    print("\nNo bet is sure to win. This is still on paper trial.")

def load(at=None):
    """The saved matches with the forecast, and the prices typed in the notebook on top. -> (slate, what was not understood)"""
    slate = paper.read_slate()
    ready(slate)
    f = paper.DATA_DIR / typed.FILE
    at = at or paper.now()
    return slate, typed.prices(f.read_text(encoding="utf-8"), [r for r in slate if paper.iso(r["kickoff_utc"]) > at]) if f.exists() else []

def text(rows, bankroll, ledger, at, found=(), calls=(), detail=True):
    """The picks as Markdown. Without detail only what to do today."""
    normal = bet_stake(bankroll)
    when = lambda r: f"{paper.iso(r['kickoff_utc']).astimezone(paper.IST):%a %d %b, %H:%M} IST"
    title = lambda r: f"{r['home']} v {r['away']}"
    by = {g: [x for x in rows if x[0] == g] for g in ("BET", "LEAN", "SKIP")}
    lines = ["# Today's picks", "", f"Made {at.astimezone(paper.IST):%a %d %b, %H:%M} IST from saved Dafabet prices, for a bankroll of ₹{bankroll:,.0f}.",
             ""]
    fresh = [x[2] for x in rows]
    if old := [t for r in fresh if (t := old_price(r))]:
        lines += [f"**Dafabet's prices here are old** ({max(old).astimezone(paper.IST):%a %d %b, %H:%M} IST), because the price feed stopped. Check each price on your screen before you place.", ""]
    elif fresh and not any(o["price"] for r in fresh for o in options(r)):
        lines += ["**No Dafabet prices came in for any match**, so the plan shows which price to look for on your screen. You can also type the prices in the PRICES box of this cell.", ""]
    lines += plan_text(fresh, at, bankroll, title, when)
    lines += parlay_text(fresh, at, bankroll, title)
    waiting = [(r, p) for r in sorted(fresh, key=lambda r: r["kickoff_utc"]) if (p := live_prices(r))]
    on_live = {id(r) for r, _ in waiting}
    lines += live_text(waiting, title, when)
    live = [(r, h) for r in fresh if id(r) not in on_live and (h := half_time(r))]
    if live:
        live.sort(key=lambda x: x[0]["kickoff_utc"])
        lines += [f"## Favourites to watch at half-time ({len(live)})", "",
                  "For minutes 45 to 50, with no red card for the favourite. Take only these live prices or higher. History gives the chances, "
                  "but not the live prices of the time, so profit is not proven. Use the small stake.", "",
                  "| Favourite | Tier | Kickoff | 0-0: to win | 0-0: Draw No Bet | 0-1 down: win or draw | 0-1 down: to win |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {team} | {tier(r)} | {when(r)} | {h['level']['win']:.2f} | {h['level']['safe']:.2f} | {h['behind']['safe']:.2f} | {h['behind']['win']:.2f} |"
                  for r, (team, h) in live] + [""]
    if not detail:
        return "\n".join(lines) + "\n"
    lines += ["---", "", "# More detail, for the record", "", "The plan and parlays above are the ones to follow. The older lists below keep their own rules, so their prices can differ.", ""]
    lines += football_text([x[2] for x in rows], at, title, when)
    lines += best_text(found, title, when)
    lines += tickets_text(found, title, normal)
    in_ticket = {id(r) for _, r in found}
    lines += [f"## Bets where the price is good too ({len(by['BET'])})", "",
              "Singles that should pay for their risk. If Dafabet now pays less than **don't take below**, leave it.", ""]
    if not by["BET"]:
        lines += ["None at the saved prices. That is normal on some days.", ""]
    for n, (_, o, r, amount) in enumerate(by["BET"], 1):
        stake = f"₹{amount}" if amount else "none, the bankroll is at its floor"
        safety = f" · Tier {t}" if (t := tier(r)) else ""
        lines += [f"### {n}. {o['name']}{_mark(o)}", f"{title(r)} · {NAMES.get(r['league'], r['league'])}{safety} · {when(r)}", "",
                  f"- **Dafabet price:** {o['price']:.2f}", f"- **Don't take below:** {o['low']:.2f}", f"- **Suggested stake:** {stake}",
                  f"- **Why:** we make it {o['p']:.0%}, and the price only needs {1 / o['price']:.0%}."]
        lines += ["- **Also in a ticket above:** stake this match once, here or there."] if id(r) in in_ticket else []
        lines += [f"- **Check:** {c}"] if (c := _checks(r, o)) else []
        lines.append("")
    lines += full_text([x[2] for x in rows], title, when)
    lines += results(ledger)
    if board := scoreboard.report(calls):
        lines += ["", *board]
    lines += ["", "A good price is not a sure win. In past seasons, wins picked by this rule came in about 67 times in 100, and the profit was"
              " too small to tell apart from luck."]
    return "\n".join(lines) + "\n"

def parlays(ledger, size):
    """[(profit, price)] of the double (2) or treble (3) in each group of kickoffs, from its likeliest logged legs, once all are settled."""
    groups = {}
    for r in ledger:
        if r["track"] == "likely":
            groups.setdefault(group(r), []).append(r)
    out = []
    for t in groups.values():
        legs = sorted(t, key=lambda r: -float(r["model_p"]))[:size]
        if len(legs) == size and all(r["status"] in paper.SETTLED for r in legs):
            out.append((math.prod(1 + float(r["pnl"]) for r in legs) - 1, math.prod(float(r["odds"]) for r in legs)))
    return out

def best_logged(ledger):
    """Ledger rows that were the bet of the day."""
    return [r for _, r in best_bets([({"p": float(r["model_p"])}, r) for r in ledger if r["track"] == "likely"]).values()]

def results(ledger):
    """Win rate next to profit for each group of picks. Both matter: a high win rate at short prices can still lose."""
    of = lambda track: [r for r in ledger if r["track"] == track]
    sure = {(r["league"], r["event_id"], r["market"], r["selection"]): r for r in of("likely") + of("pick") if float(r["model_p"]) >= SURE}
    lines = ["## How the picks are doing (on paper)", "", "| Picks | Finished | Won | Win rate | Win rate needed | Profit per ₹100 | Open |",
             "|---|---|---|---|---|---|---|"]
    def line(name, done, still):        # done: [(profit on a stake of 1, price)]
        decided = [x for x in done if x[0]]     # a returned stake is neither won nor lost
        won = sum(x > 0 for x, _ in decided)
        rate = f"{won / len(decided):.0%} | {sum(1 / o for _, o in decided) / len(decided):.0%}" if decided else "- | -"
        profit = f"{100 * sum(x for x, _ in done) / len(done):+.1f}" if done else "-"
        lines.append(f"| {name} | {len(done)} | {won} | {rate} | {profit} | {still} |")
    for name, t in (("Bet of the day", best_logged(ledger)), ("Bets", of("pick")), ("Leans (older rule)", of("lean")), ("Plan at our price", of("plan")), ("Plan a little under our price", of("small")), ("Ticket legs as singles", of("likely")), ("80%+ picks", sure.values())):
        done = [(float(r["pnl"]), float(r["odds"])) for r in t if r["status"] in paper.SETTLED]
        line(name, done, len(t) - len(done))
    line("Ticket doubles", parlays(ledger, 2), "-")
    line("Ticket trebles", parlays(ledger, 3), "-")
    return lines + ["", "**Win rate needed** is what the prices ask for just to break even: 80% at 1.25, 67% at 1.50. Judge each group after 100 finished."]

def log(rows, ledger, at, found=()):
    """New ledger rows for bets, leans, likely ones and the plan that are not logged yet. One per match in each group."""
    kind = {"pick": "pick", "lean": "pick", "plan": "plan", "small": "plan", "likely": "likely"}
    key = lambda track, r: (kind[track], r["league"], r["kickoff_utc"][:10], paper.norm(r["home"]), paper.norm(r["away"]))
    have = {key(r["track"], r) for r in ledger if r["track"] in kind}
    new = []
    todo = [({"BET": "pick", "LEAN": "lean"}.get(grade), o, r) for grade, o, r, _ in rows] + [("likely", o, r) for o, r in found]
    todo += [({"full": "plan", "small": "small"}.get(p[0]), p[1], r) for *_, r, _ in rows if (p := plan(r))]
    for track, o, r in todo:
        free_score = r["league"] in CORE or r["league"] in LIVE_LEAGUES     # only a bet is worth a paid score request
        if not track or paper.OLD_PRICE in (r.get("flags") or "") or key(track, r) in have or not r.get("event_id") or (track != "pick" and not free_score):
            continue
        new.append({"track": track, "event_id": r["event_id"], "market": o["market"],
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
    if past is not None:
        add_table(slate, past)
    calls = scoreboard.read()
    try:
        model = football.Model()
        add_football(slate, model)
        calls = scoreboard.nightly(model)
    except (OSError, ValueError, KeyError) as err:      # the priced picks must still come out
        print(f"[!] No football model today: {type(err).__name__}: {err}")
    paper.write_slate(slate)
    rows = card(slate, at, bankroll)
    found = likely(slate, at)
    new = log(rows, ledger, at, found)
    if new:
        paper.write_ledger(ledger + new)
    page = text(rows, bankroll, ledger + new, at, found, calls)
    (paper.DATA_DIR / "PICKS.md").write_text(page, encoding="utf-8")
    print(page)
    if message := phone(rows, at):
        import star_board
        star_board.send("Today's picks", message)

def phone(rows, at):
    """The plan and the parlays, for the morning notification."""
    lines, slate = [], [r for *_, r, _ in rows]
    for r, what, o, full, low in sorted(_planned(slate, at), key=lambda x: x[0]["kickoff_utc"]):
        if what != "low":
            now = f"now {o['price']:.2f}, not below {low:.2f}" if o["price"] else f"normal from {full:.2f}, small from {low:.2f}"
            lines.append(f"PLAN {paper.iso(r['kickoff_utc']).astimezone(paper.IST):%H:%M} {o['name']} ({r['home']} v {r['away']}): {now}")
    for (day, i), legs in parlay_legs(slate, at):
        lines.append(f"PARLAY {GROUPS[i][1]}: {' + '.join(o['name'] for _, _, o, *_ in legs)}, not below {math.prod(x[4] for x in legs):.2f}")
    return "\n".join(lines)

def show(bankroll, prices=None, detail=False):
    if prices is not None:
        paper.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (paper.DATA_DIR / typed.FILE).write_text(prices, encoding="utf-8")
    at, ledger = paper.now(), paper.read_ledger()
    slate, problems = load(at)
    for p in problems:
        print(f"**Price not used:** {p}\n")
    print(text(card(slate, at, bankroll), bankroll, ledger, at, likely(slate, at), scoreboard.read(), detail))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["nightly", "show"])
    ap.add_argument("--bankroll", type=float, default=0, help="0 for the saved amount")
    ap.add_argument("--prices", help='prices from your screen, e.g. "Buriram 1.38, Arsenal dnb 1.25"')
    ap.add_argument("--detail", action="store_true", help="also the older lists, the results and the scoreboard")
    a = ap.parse_args()
    money = paper.bankroll(a.bankroll)
    nightly(money) if a.command == "nightly" else show(money, a.prices, a.detail)

if __name__ == "__main__":
    main()
