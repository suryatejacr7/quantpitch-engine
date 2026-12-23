"""AI_DAFA 3 daily picks: at most one bet per match, in plain words.

  python picks.py nightly                     forecast the saved matches, log the picks on paper, write PICKS.md
  python picks.py show --bankroll 3100        print the picks again from the saved list (no odds requests)

BET   a win worth at least its price by the forecast (100%). Other bet types, and leagues outside the ten the
      forecast was tested on, must be worth 2% more than their price and get the small stake.
LEAN  the same, up to 2% short of that. Such wins about broke even in seven seasons, so they get no stake.
Both kinds are logged in the ledger ("pick" and "lean"), so the results show whether the rule works.
"""
import argparse
import math

import forecast
import paper
from core import CORE, LIVE_LEAGUES

MIN_PRICE, MAX_PRICE = 1.20, 2.20       # the range the win rule was tested in
MIN_CHANCE = 0.45
SLACK = 0.02                            # how far short of BET a LEAN may be
MAX_BETS = 4                            # stakes a day, best chances first
STAKE, SMALL_STAKE = 0.02, 0.01         # share of the bankroll: tested wins at 60% or more, everything else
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

def card(slate, at):
    """[(grade, bet, row, stake share)], bets first, then by chance."""
    rows = [(*choose(r), r) for r in slate if paper.iso(r["kickoff_utc"]) > at]
    order = {"BET": 0, "LEAN": 1, "SKIP": 2}
    rows.sort(key=lambda x: (order[x[0]], -(x[1]["p"] if x[1] else 0)))
    out, used = [], {}
    for grade, o, r in rows:
        day = paper.iso(r["kickoff_utc"]).astimezone(paper.IST).date()
        share = 0
        if grade == "BET" and used.get(day, 0) < MAX_BETS:
            used[day] = used.get(day, 0) + 1
            share = STAKE if o["bet"] == "Win" and o["p"] >= 0.6 and r["league"] in CORE else SMALL_STAKE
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
    when = lambda r: f"{paper.iso(r['kickoff_utc']).astimezone(paper.IST):%a %d %b, %H:%M} IST"
    title = lambda r: f"{r['home']} v {r['away']}"
    by = {g: [x for x in rows if x[0] == g] for g in ("BET", "LEAN", "SKIP")}
    lines = ["# Today's picks", "", f"Made {at.astimezone(paper.IST):%a %d %b, %H:%M} IST from saved Dafabet prices, for a bankroll of ₹{bankroll:,.0f}.",
             "Check the price before you bet. If Dafabet now pays less than **don't take below**, leave it.", ""]
    lines += [f"## Bets ({len(by['BET'])})", ""]
    if not by["BET"]:
        lines += ["None at the saved prices. That is normal on some days.", ""]
    for n, (_, o, r, share) in enumerate(by["BET"], 1):
        stake = f"₹{max(10, round(share * bankroll / 10) * 10):,.0f}" if share else "none, the daily limit is reached"
        lines += [f"### {n}. {o['name']}", f"{title(r)} · {NAMES.get(r['league'], r['league'])} · {when(r)}", "",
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
    rows = card(slate, at)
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
    at = paper.now()
    print(text(card(slate, at), bankroll, paper.read_ledger(), at))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["nightly", "show"])
    ap.add_argument("--bankroll", type=float, default=3100)
    a = ap.parse_args()
    {"nightly": nightly, "show": show}[a.command](a.bankroll)

if __name__ == "__main__":
    main()
