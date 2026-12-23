"""AI_DAFA 3 daily picks: at most one bet per match, in plain words.

  python picks.py nightly                     forecast the saved matches, log the picks on paper, write PICKS.md
  python picks.py show --bankroll 3100        print the picks again from the saved list (no odds requests)

No bet counts when Dafabet and Pinnacle disagree by more than paper.BOOK_GAP: one of the two prices is probably old.
BET   a win worth at least its price by the forecast (100%). Other bet types, and leagues outside the ten the
      forecast was tested on, must be worth 2% more than their price and get the small stake.
LEAN  the same, up to 2% short of that. Such wins about broke even in seven seasons, so they get no stake.
Stakes are a share of the bankroll and go up a level only when the logged bets earn it (LEVELS).
Both kinds are logged in the ledger ("pick" and "lean"), so the results show whether the rule works.
"Most likely to win" is a separate list: the likeliest bets at 1.20 or higher whatever the price is worth, logged as "likely".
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
MAX_STAKE = 300                         # rupees on one bet, Surya's own limit
LIKELY, LIKELY_CHANCE = 5, 0.60         # length of the "Most likely to win" list, lowest chance on it
SURE = 0.80                             # marked in the lists: 552 such past bets at 1.20 or higher won 80%, at a 3% loss
FAIR_VALUE = 0.96                       # a price worth less than this lost clearly in the tests, so it counts as poor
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

def _mark(o):
    return " (80%+ pick)" if o["p"] >= SURE else ""

def stake_reason(r, o, share, bankroll):
    """One line on why this amount. The amount itself is Surya's call."""
    if o["bet"] == "Win" and o["p"] >= 0.6 and r["league"] in CORE:
        why = "full size, because it is a win we rate 60% or more in a league we tested"
    elif r["league"] not in CORE:
        why = "small size, because our tests don't cover this competition"
    elif o["bet"] != "Win":
        why = "small size, because we have no long test of this bet type"
    else:
        why = "small size, because we rate it under 60%"
    left = bankroll * (1 - share) ** 10
    return f"{why}. Ten losses in a row at {share:.1%} would still leave about ₹{round(left, -1):,.0f} of ₹{bankroll:,.0f}."

def ist_day(r):
    return paper.iso(r["kickoff_utc"]).astimezone(paper.IST).date()

def worth(o):
    """What a stake of 1 returns on average by the forecast."""
    return 1 + o["value"]

def verdict(o):
    return "good" if o["price"] >= o["low"] else "fair" if worth(o) >= FAIR_VALUE else "poor"

def likely(slate, at):
    """[(bet, row)]: the likeliest bet at MIN_PRICE or higher per match, best chances first. Goals only if nothing else fits."""
    out = []
    for r in slate:
        if paper.iso(r["kickoff_utc"]) <= at:
            continue
        fits = [o for o in bets(r) if o["price"] >= MIN_PRICE and o["p"] >= LIKELY_CHANCE and o["gap"] <= paper.BOOK_GAP]
        fits = [o for o in fits if o["bet"] != "Goals"] or fits
        if fits:
            out.append((max(fits, key=lambda o: o["p"]), r))
    return sorted(out, key=lambda x: -x[0]["p"])[:LIKELY]

def double(found):
    """The two likeliest bets on the same day (IST) that don't have a poor price, or None."""
    days = {}
    for x in found:
        if verdict(x[0]) != "poor":
            days.setdefault(ist_day(x[1]), []).append(x)
    pairs = [legs[:2] for legs in days.values() if len(legs) > 1]
    return max(pairs, key=lambda legs: legs[0][0]["p"] * legs[1][0]["p"], default=None)

def _rupees(share, bankroll):
    return min(MAX_STAKE, math.floor(share * bankroll / 10 + 0.5 + 1e-9) * 10)

def likely_text(found, title, when, stake):
    lines = ["## Most likely to win", "", f"The best chances today at {MIN_PRICE:.2f} or higher, whatever the price is worth. None of them is sure. "
             "This list is separate from the bets above, so don't stake the same match twice.", ""]
    if not found:
        return lines + [f"No bet has a chance of {LIKELY_CHANCE:.0%} or more at {MIN_PRICE:.2f} or higher.", ""]
    lines += ["| Bet | Match | Kickoff | Tier | Our chance | Dafabet | Price |", "|---|---|---|---|---|---|---|"]
    lines += [f"| **{o['name']}** | {title(r)} | {when(r)} | {tier(r) or '-'} | {o['p']:.0%}{_mark(o)} | {o['price']:.2f} | {verdict(o)} |" for o, r in found]
    lines += ["", "**good:** the price pays for the risk. **fair:** a little short: in past seasons such bets lost about ₹2 per ₹100 staked. **poor:** they won often but lost ₹3 to ₹6 per ₹100, so skip it.",
              f"**80%+ pick:** {SURE:.0%} or more by our forecast. In past seasons 552 such bets at {MIN_PRICE:.2f} or higher did win 80% of the time, "
              "about one day in four had one, and they still lost about ₹3 per ₹100 because the prices were near 1.21.",
              f"Suggested stake for a good or fair one: {stake}, small because this list loses a little on average. Draw No Bet chances leave out draws, which return the stake.", ""]
    if legs := double(found):
        (a, _), (b, _) = legs
        p, price, back = a["p"] * b["p"], a["price"] * b["price"], worth(a) * worth(b)
        single = (worth(a) + worth(b)) / 2
        cost = lambda v: f"{'loses' if v < 1 else 'makes'} about ₹{abs(v - 1) * 100:.1f}"
        lines += [f"**Best double:** {a['name']} + {b['name']} at about {price:.2f}. Both win about {p:.0%} of the time, so it fails about {1 - p:.0%}. "
                  f"On average ₹100 on the double {cost(back)}; ₹50 on each as singles {cost(single)}. Stake at most {stake}.", ""]
    return lines

def _checks(r, o):
    notes = []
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
    return f"nearest is {o['name']} at {o['low']:.2f} or higher (" + (f"now {o['price']:.2f})" if o["price"] else "no price saved)")

def advice(r, share=None, bankroll=0):
    """(grade, plain words) for one match, the same decision as in Today's picks. Used by paper.py today and shortlist.py."""
    grade, o = choose(r)
    if grade == "SKIP":
        return grade, why_not(o) + "."
    chance = f"we make it {o['p']:.0%}, now {o['price']:.2f}"
    if grade == "LEAN":
        return grade, f"no stake. Only take {o['name']} at {o['low']:.2f} or higher ({chance})."
    stake = "" if share is None else f" Suggested stake ₹{_rupees(share, bankroll):,.0f}." if share else " No stake: the daily or floor limit is reached."
    checks = _checks(r, o)
    return grade, f"{o['name']}, not below {o['low']:.2f} ({chance}).{stake}" + (f" {checks}" if checks else "")

def lowest_prices(r):
    """Each bet type in brief, likeliest side: lowest price worth taking, then the saved price."""
    out, every = [], options(r)
    for bet in paper.BETS:
        side = [o for o in every if o["bet"] == bet]
        if not side:
            out.append(f"{bet}: no fair price")
            continue
        many = bet == "Goals" and any(o["price"] for o in side)     # many lines: the one nearest its lowest price
        o = max(side, key=lambda o: o["price"] / o["low"] if many else o["p"])
        saved = f"now {o['price']:.2f}" if o["price"] else "no price saved"
        out.append(f"{o['name']} {o['low']:.2f} ({saved}{'' if o['tested'] else ', our estimate'})")
    return " | ".join(out)

def print_advice(slate, at, bankroll):
    """Every match with the grade, lowest price and stake of Today's picks."""
    ready(slate)
    rows = card(slate, at, bankroll, *stakes(paper.read_ledger(), bankroll)[1:3])
    count = lambda g: sum(x[0] == g for x in rows)
    print(f"\n=== WHAT TO DO ({count('BET')} BET | {count('LEAN')} LEAN | {count('SKIP')} SKIP), the same as Today's picks ===")
    print("Check the price on Dafabet before you bet. If it is below the lowest price shown, don't take it.")
    print("'Lowest prices' covers Win, Draw No Bet, BTTS, Double Chance and Goals: the price to wait for, then the saved one.")
    print("The 'Most likely to win' list is only in Today's picks.")
    if not count("BET"):
        print("No match is a bet at the saved prices. No bet is a normal result.")
    for grade, _, r, share in rows:
        print(f"\n{grade}: {r['home']} v {r['away']} ({r['league']}, {paper.iso(r['kickoff_utc']).astimezone(paper.IST):%d %b %H:%M} IST)"
              f"\n   {advice(r, share, bankroll)[1]}\n   Lowest prices: {lowest_prices(r)}")
    print("\nBET means the price is good compared with our forecast, not that it will win. This is still on paper trial.")

def text(rows, bankroll, ledger, at, found=()):
    """The picks as Markdown."""
    level, main, small, after = stakes(ledger, bankroll)
    when = lambda r: f"{paper.iso(r['kickoff_utc']).astimezone(paper.IST):%a %d %b, %H:%M} IST"
    title = lambda r: f"{r['home']} v {r['away']}"
    by = {g: [x for x in rows if x[0] == g] for g in ("BET", "LEAN", "SKIP")}
    lines = ["# Today's picks", "", f"Made {at.astimezone(paper.IST):%a %d %b, %H:%M} IST from saved Dafabet prices, for a bankroll of ₹{bankroll:,.0f}.",
             "Check the price before you bet. If Dafabet now pays less than **don't take below**, leave it.", ""]
    lines += [f"**Stakes, {f'level {level} of {len(LEVELS)}' if level else 'low bankroll'}:** {main:.1%} on wins we rate 60% or more in the tested leagues, "
              f"{small:.1%} on other bets, at most {DAY_CAP:.0%} a day." + (f" Next: {after}." if after else "")
              + f" These are suggestions: the amount is your call, up to your own ₹{MAX_STAKE}.", ""]
    lines += [f"## Bets ({len(by['BET'])})", ""]
    if not by["BET"]:
        lines += ["None at the saved prices. That is normal on some days.", ""]
    for n, (_, o, r, share) in enumerate(by["BET"], 1):
        stake = f"₹{_rupees(share, bankroll):,.0f}" if share else "none, the daily or floor limit is reached"
        group = f" · Tier {t}" if (t := tier(r)) else ""
        lines += [f"### {n}. {o['name']}{_mark(o)}", f"{title(r)} · {NAMES.get(r['league'], r['league'])}{group} · {when(r)}", "",
                  f"- **Dafabet price:** {o['price']:.2f}", f"- **Don't take below:** {o['low']:.2f}", f"- **Suggested stake:** {stake}",
                  f"- **Why:** we make it {o['p']:.0%}, and the price only needs {1 / o['price']:.0%}."]
        lines += [f"- **Why this stake:** {stake_reason(r, o, share, bankroll)}"] if share else []
        lines += [f"- **Check:** {c}"] if (c := _checks(r, o)) else []
        lines.append("")
    room = bankroll - FLOOR >= 10
    lines += likely_text(found, title, when, f"₹{_rupees(small, bankroll):,.0f}" if room else "none, the bankroll is at its floor")
    if by["LEAN"]:
        lines += [f"## Leans ({len(by['LEAN'])}): likely, but the price is slightly short", "",
                  "No stake. Bet one only if Dafabet reaches the price in the last column.", "",
                  "| Match | Kickoff | Lean | Chance | Price now | Bet at |", "|---|---|---|---|---|---|"]
        lines += [f"| {title(r)} | {when(r)} | {o['name']} | {o['p']:.0%} | {o['price']:.2f} | {o['low']:.2f} |" for _, o, r, _ in by["LEAN"]] + [""]
    if by["SKIP"]:
        lines += [f"## Skip ({len(by['SKIP'])})", ""]
        for _, o, r, _ in by["SKIP"]:
            why = why_not(o)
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
    lines += results(ledger)
    lines += ["", "A good price is not a sure win. In past seasons, wins picked by this rule came in about 67 times in 100, and the profit was"
              " too small to tell apart from luck."]
    return "\n".join(lines) + "\n"

def doubles(ledger):
    """[(profit, price)] of each day's double: the two likeliest "likely" rows without a poor price, once both are settled."""
    days = {}
    for r in ledger:
        if r["track"] == "likely" and 1 + float(r["ev"]) >= FAIR_VALUE:
            days.setdefault(ist_day(r), []).append(r)
    out = []
    for t in days.values():
        legs = sorted(t, key=lambda r: -float(r["model_p"]))[:2]
        if len(legs) == 2 and all(r["status"] in paper.SETTLED for r in legs):
            out.append((math.prod(1 + float(r["pnl"]) for r in legs) - 1, math.prod(float(r["odds"]) for r in legs)))
    return out

def results(ledger):
    """Win rate next to profit for each group of picks. Both matter: a high win rate at short prices can still lose."""
    group = lambda track: [r for r in ledger if r["track"] == track]
    sure = {(r["league"], r["event_id"], r["market"], r["selection"]): r for r in group("likely") + group("pick") if float(r["model_p"]) >= SURE}
    lines = ["## How the picks are doing (on paper)", "", "| Picks | Finished | Won | Win rate | Win rate needed | Profit per ₹100 | Open |",
             "|---|---|---|---|---|---|---|"]
    def line(name, done, still):        # done: [(profit on a stake of 1, price)]
        decided = [x for x in done if x[0]]     # a returned stake is neither won nor lost
        won = sum(x > 0 for x, _ in decided)
        rate = f"{won / len(decided):.0%} | {sum(1 / o for _, o in decided) / len(decided):.0%}" if decided else "- | -"
        profit = f"{100 * sum(x for x, _ in done) / len(done):+.1f}" if done else "-"
        lines.append(f"| {name} | {len(done)} | {won} | {rate} | {profit} | {still} |")
    for name, t in (("Bets", group("pick")), ("Leans", group("lean")), ("Most likely to win", group("likely")), ("80%+ picks", sure.values())):
        done = [(float(r["pnl"]), float(r["odds"])) for r in t if r["status"] in paper.SETTLED]
        line(name, done, len(t) - len(done))
    line("Doubles from the likely list", doubles(ledger), "-")
    return lines + ["", "**Win rate needed** is what the prices ask for just to break even: 80% at 1.25, 67% at 1.50. Judge each group after 100 finished."]

def log(rows, ledger, at, found=()):
    """New ledger rows for bets, leans and likely ones that are not logged yet. One per match in each group."""
    key = lambda track, r: (track == "likely", r["league"], r["kickoff_utc"][:10], paper.norm(r["home"]), paper.norm(r["away"]))
    have = {key(r["track"], r) for r in ledger if r["track"] in ("pick", "lean", "likely")}
    new = []
    todo = [({"BET": "pick", "LEAN": "lean"}.get(grade), o, r) for grade, o, r, _ in rows] + [("likely", o, r) for o, r in found]
    for track, o, r in todo:
        free_score = r["league"] in CORE or r["league"] in LIVE_LEAGUES     # only a bet is worth a paid score request
        if not track or key(track, r) in have or not r.get("event_id") or (track != "pick" and not free_score):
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
    paper.write_slate(slate)
    rows = card(slate, at, bankroll, *stakes(ledger, bankroll)[1:3])
    found = likely(slate, at)
    new = log(rows, ledger, at, found)
    if new:
        paper.write_ledger(ledger + new)
    page = text(rows, bankroll, ledger + new, at, found)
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
    ready(slate)
    at, ledger = paper.now(), paper.read_ledger()
    print(text(card(slate, at, bankroll, *stakes(ledger, bankroll)[1:3]), bankroll, ledger, at, likely(slate, at)))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["nightly", "show"])
    ap.add_argument("--bankroll", type=float, default=3100)
    a = ap.parse_args()
    {"nightly": nightly, "show": show}[a.command](a.bankroll)

if __name__ == "__main__":
    main()
