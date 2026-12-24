"""Side check for Surya's instinct: one match and one bet in, a short answer out, and the call goes on the scoreboard.

  python instinct.py "Al Nassr" "Al Hilal" --bet home --price 1.80 --league KSA --why "score in every match"
  python instinct.py "Al Nassr" "Al Hilal" --bet home --price 2.10 --minute 35 --score 0-1 --before 1.55,4.2,6.0

A match in play is found by itself when ESPN covers it. Otherwise give --minute and --score, and --before with the three prices from
before kickoff when the match is not on our list. Bets are named as in live_check.py. --no-save leaves the scoreboard alone.

It checks the match against how Surya decides: the stronger team, in good form, still the favourite when it is behind. Those checks explain
the read. The answer comes from our chance and the price, and Surya's own record moves that chance once enough calls have finished
(scoreboard.gut).
"""
import argparse
from datetime import timedelta

import numpy as np

import football
import live_board
import live_check
import live_model
import paper
import picks
import scoreboard

GOOD_FORM = 0.55            # win chance by the football model, which sees no prices
SHORT = 2.0                 # Surya backs a side priced below this against one priced above it
LAST_MINUTE = 70            # later than this few teams come back


def find(home, away, rows, key=lambda r: (r["home"], r["away"])):
    """The one row with these two teams, or None."""
    same = live_board._teams_match
    found = [r for r in rows if same(home, key(r)[0]) and same(away, key(r)[1])]
    return found[0] if len(found) == 1 else None


def start_chances(before, model):
    """bet -> chance before kickoff, a returned stake counting as no bet. before: [home, draw, away, goal line, over]."""
    line, over = (2.5, live_model.usual_over(*before[:3])) if before[4] is None else (before[3], before[4])
    grid, h, a = live_model.table(*live_model.rates(before[0], before[2], over, line), np.zeros(1), np.zeros(1), model["draw"])
    out = {}
    for bet in live_check.menu(0):
        x = live_check.outcome(bet, h, a)
        won, lost = float((grid * np.clip(x, 0, 1)).sum()), float((grid * np.clip(-x, 0, 1)).sum())
        out[bet] = won / (won + lost)
    return out


def reasons(side, before, form, m=None, now=None):
    """[(True, False or None when unknown, words)]: how Surya decides, checked. now: chances during the match."""
    i, j = (0, 2) if side == "home" else (2, 0)
    out = [(before[i] > before[j], f"stronger team before kickoff ({before[i]:.0%} against {before[j]:.0%})"),
           (None if form is None else form[i] >= GOOD_FORM, "good form" + ("" if form is None else f" (football model {form[i]:.0%} to win)"))]
    if m:
        me, them = (m["H"], m["A"]) if side == "home" else (m["A"], m["H"])
        other = "away" if side == "home" else "home"
        out += [(now[side] > now[other], f"still likelier to win than the opponent ({now[side]:.0%} against {now[other]:.0%})"),
                (now[side] >= 1 / SHORT > now[other], f"fair price below {SHORT:.0f}, opponent above it ({1 / now[side]:.2f} and {1 / now[other]:.2f})"),
                (me["g"] - them["g"] >= -1, "at most one goal behind"), (me["red"] <= them["red"], "no extra red card"),
                (m["min"] <= LAST_MINUTE, f"time left (minute {m['min']})")]
    return out


def decide(chance, price, live, tested=True):
    """BET, FAIR or SKIP, by the limits of Quick live check during a match and of Today's picks before it."""
    if live:
        need, cost = live_check.lowest(chance, tested), live_check.FAIR_COST
    else:
        need, cost = 1 / chance, 1 - picks.FAIR_VALUE
    return "BET" if need and price >= need else "FAIR" if chance * price >= 1 - cost else "SKIP"


def answer(home, away, bet, price, before, form=None, m=None, calls=(), model=None):
    """-> (lines to show, our chance without Surya's record or None). m: the match in play, or None before kickoff."""
    model = model or live_model.load()
    lift, n, *_ = scoreboard.gut(calls)
    name, warnings, tested = live_check.bet_name(bet, home, away), [], True
    if m:
        judged = live_check.judge(m, bet, price, before, model)
        if judged["system"] == "NO ANSWER":
            return [f"NO ANSWER: {judged['reason']}", *judged["warnings"]], None
        now = {b: w / (w + l) for b, (w, l) in live_check.chances(m, before, model).items() if w + l > 1e-6}
        chance, warnings, tested = now[bet], judged["warnings"], m["lg"] in model["test"]["leagues"]
    else:
        judged, now = None, start_chances(before, model)
        if bet not in now:
            raise ValueError("That goal line is not on the menu.")
        chance = now[bet]
    ours = min(0.97, max(0.03, chance + lift))
    say = decide(ours, price, bool(m), tested)
    if judged and chance - 1 / price > live_check.TOO_GOOD:
        say = "SKIP"
        warnings = [judged["reason"], *warnings]
    profit = 100 * (ours * price - 1)
    lines = [f"{say}: {name} at {price:.2f}. We make it {ours:.0%}, the price needs {1 / price:.0%}.",
             f"On average {'+' if profit >= 0 else '-'}₹{abs(profit):.0f} per ₹100" + (" (returned stakes left out)." if bet.endswith("-dnb") else ".")]
    if bet.split("-")[0] in ("home", "away"):
        side = bet.split("-")[0]
        checks = reasons(side, before, form, m, now)
        known = [ok for ok, _ in checks if ok is not None]
        lines += ["", f"Your way of deciding: {sum(known)} of {len(known)} fit."]
        lines += [f"{'?' if ok is None else '+' if ok else '-'} {words}{' (not known)' if ok is None else ''}" for ok, words in checks]
        others = [b for b in (side, f"{side}-dnb", f"{side}-dc") if b != bet and b in now]
        lines += ["", "Same team, other bets: " + ", ".join(f"{live_check.bet_name(b, home, away)} {now[b]:.0%} (break-even {1 / now[b]:.2f})" for b in others)]
    lines += ["", scoreboard.gut_line(calls) if n < scoreboard.GUT_FROM else f"Your record moved our chance by {100 * lift:+.1f} points."]
    return lines + [f"Note: {w}" for w in warnings], chance


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("home")
    ap.add_argument("away")
    ap.add_argument("--bet", required=True)
    ap.add_argument("--price", type=float, required=True)
    ap.add_argument("--league", default="")
    for k in ("minute", "score", "why", "tags"):
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--red", default="0-0", help="red cards, home-away")
    ap.add_argument("--before", default="", help="prices from before kickoff: home,draw,away")
    ap.add_argument("--kickoff", default="", help='India time, "2026-12-28 23:30"; only for a match that is not on our list')
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    code, now = a.league.upper(), paper.now()
    try:
        typed = live_check.check_pre(a.before.split(",") if a.before else [])
        listed = find(a.home, a.away, [r for r in paper.read_slate() if abs(paper.iso(r["kickoff_utc"]) - now) < timedelta(days=2)])
        code = code or (listed["league"] if listed else "")
        if listed:                      # one spelling, so the score is found later
            a.home, a.away = listed["home"], listed["away"]
        m = None
        if a.minute:
            (h, w), (rh, rw) = scoreboard.pair(a.score), scoreboard.pair(a.red)
            m = live_check.typed_match({"home": a.home, "away": a.away, "minute": a.minute, "league": code, "score_h": h, "score_a": w, "red_h": rh, "red_a": rw})
        elif not a.kickoff:
            m = find(a.home, a.away, live_check.live_matches(), lambda r: (r["H"]["full_name"], r["A"]["full_name"]))
            code = code or (m["lg"] if m else "")
        if m:
            before = live_check.price_before(m, typed)[0] or listed_price(listed)
        elif typed:
            before = [*(float(v) for v in live_check.devig(typed)), None, None]
        else:
            before = listed_price(listed)
        football_model = football.Model()
        ids = [football_model.find(t, code) for t in (a.home, a.away)]
        form = football_model.chances(*ids, code) if None not in ids else None
        if not before:
            raise ValueError("No price from before kickoff was found. Add --before home,draw,away.")
        calls = scoreboard.read()
        lines, chance = answer(a.home, a.away, a.bet, a.price, before, form, m, calls)
        print("\n".join(lines))
        if a.no_save or chance is None:
            return
        kickoff = a.kickoff or (paper.iso(listed["kickoff_utc"]) if listed else now - timedelta(minutes=m["min"]) if m else None)
        if kickoff is None:
            raise ValueError("Not saved: add --kickoff, because the match is not on our list.")
        if not isinstance(kickoff, str):
            kickoff = kickoff.astimezone(paper.IST).strftime(scoreboard.TIME)
        call = {"made_ist": now.astimezone(paper.IST).strftime(scoreboard.TIME), "who": "surya", "league": code, "kickoff_ist": kickoff, "home": a.home,
                "away": a.away, "bet": a.bet, "price": f"{a.price:.2f}", "chance": f"{chance:.3f}", "tags": a.tags, "why": a.why,
                "minute": m["min"] if m else "", "score": f"{m['H']['g']}-{m['A']['g']}" if m else ""}
        scoreboard.write(scoreboard.add(calls, call, football_model))
        print("\nSaved on the scoreboard.")
    except ValueError as err:
        raise SystemExit(str(err))


def listed_price(r):
    """[home, draw, away, goal line, over] from a row of our price list, or None."""
    if not r or not (p := picks.fair_price(r)):
        return None
    over = float(r["p_o25"]) if r.get("p_o25") and "no Pinnacle O2.5" not in r["flags"] else None
    return [*p, 2.5, over]


if __name__ == "__main__":
    main()
