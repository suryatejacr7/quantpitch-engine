"""Scoreboard: Surya's calls, Claude's calls and the football model's on the same matches, with the reasons behind them.

  python scoreboard.py add --who surya --home "Al Nassr" --away "Al Hilal" --league KSA --kickoff "2026-12-28 23:30" \\
         --bet home --price 1.80 --tags "stronger team,good form" --why "Al Nassr score in every match"
  python scoreboard.py add ... --minute 35 --score 0-1        the same for a call made during the match
  python scoreboard.py final "Al Nassr" "Al Hilal" 3-1        a score ESPN doesn't have (90 minutes)
  python scoreboard.py review "Al Nassr" "Al Hilal" "The first goal came from a penalty ..."
  python scoreboard.py nightly                                fill in scores from ESPN
  python scoreboard.py report

Bets are home, away, home-dnb, away-dnb, home-dc, away-dc, btts, btts-no, over-2.5, away-ah+1 (Asian handicap) and so on, as in live_check.py.
Calls are kept in calls.csv next to the ledger. A call made before kickoff brings in the model's own call on that match.
Write a call down before its result is known; `add` refuses one for a match that must be over. Money bets stay in bets.csv.
"""
import argparse
import csv
from datetime import datetime, timedelta

import football
import paper
from live_check import bet_name, outcome

CALLS = "calls.csv"
FIELDS = ["made_ist", "who", "league", "kickoff_ist", "home", "away", "bet", "minute", "score", "price", "chance",
          "tags", "why", "ft", "result", "review"]
WHO = ("surya", "claude", "model")
ENOUGH = 100                            # finished calls before a comparison says anything
TAG_ENOUGH = 30
GUT_FROM, GUT_PULL, GUT_MOST = 30, 100, 0.05     # Surya's record counts from 30 calls, half of it at 100, and moves a chance 5 points at most
OVER = timedelta(hours=2, minutes=30)   # after kickoff
TIME = "%Y-%m-%d %H:%M"


def read():
    f = paper.DATA_DIR / CALLS
    if not f.exists():
        return []
    with f.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(rows):
    paper.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = paper.DATA_DIR / (CALLS + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(paper.DATA_DIR / CALLS)


def match(r):
    return r["kickoff_ist"][:10], paper.norm(r["home"]), paper.norm(r["away"])


def pair(text):
    """'2-1' -> (2, 1)"""
    h, _, a = text.partition("-")
    return int(h), int(a)


def at_ist(text):
    return datetime.strptime(text, TIME).replace(tzinfo=paper.IST)


# ---------------------------------------------------------------- adding calls
def add(rows, call, model=None):
    """rows with this call, and the model's own when it can rate the match. model: a football.Model."""
    made = at_ist(call["made_ist"])
    if made > at_ist(call["kickoff_ist"]) + OVER:
        raise ValueError("This match must be over. A call written down after the result can't be counted.")
    if made > at_ist(call["kickoff_ist"]) and not call.get("minute"):
        raise ValueError("The match has started: add --minute and --score.")
    if call["who"] not in WHO:
        raise ValueError(f"who must be one of {', '.join(WHO)}")
    outcome(call["bet"], 0, 0)          # refuses an unknown bet
    if call.get("score"):
        pair(call["score"])
    same = [r for r in rows if match(r) == match(call)]
    if any(r["who"] == call["who"] and r["bet"] == call["bet"] and bool(r["minute"]) == bool(call.get("minute")) for r in same):
        raise ValueError("This call is already on the scoreboard.")
    out = [*rows, {k: call.get(k, "") for k in FIELDS}]
    if model and not call.get("minute") and not any(r["who"] == "model" for r in same) and (own := model_call(call, model)):
        out.append(own)
    return out


def model_call(call, model):
    """The football model's likeliest winner of this match, or None."""
    ids = [model.find(call[k], call["league"]) for k in ("home", "away")]
    p = model.chances(*ids, call["league"]) if None not in ids else None
    if not p:
        return None
    side = "home" if p[0] >= p[2] else "away"
    return {**dict.fromkeys(FIELDS, ""), **{k: call[k] for k in ("made_ist", "league", "kickoff_ist", "home", "away")},
            "who": "model", "bet": side, "chance": f"{max(p[0], p[2]):.3f}"}


# ---------------------------------------------------------------- results
def grade(r):
    """won, half won, returned, half lost or lost."""
    share = float(outcome(r["bet"], *pair(r["ft"])))
    return {1: "won", 0.5: "half won", 0: "returned", -0.5: "half lost", -1: "lost"}[share]


def finish(rows, key, ft):
    for r in rows:
        if match(r) == key and not r["ft"]:
            r["ft"] = ft
            r["result"] = grade(r)


def nightly(model=None):
    """Fill in the 90-minute scores ESPN has. -> all rows"""
    rows = read()
    todo = {match(r): r for r in rows if not r["ft"] and at_ist(r["kickoff_ist"]) + OVER < paper.now()}
    if not todo:
        return rows
    model = model or football.Model()
    first = min(at_ist(r["kickoff_ist"]) for r in todo.values()) - timedelta(days=1)
    played = {(m["home"]["id"], m["away"]["id"], paper.iso(m["date"]).astimezone(paper.IST).strftime("%Y-%m-%d")): f"{m['hg']}-{m['ag']}"
              for m in football.results(first.strftime("%Y-%m-%dT%H:%MZ"))}
    for key, r in todo.items():
        ids = tuple(model.find(r[k], r["league"]) for k in ("home", "away"))
        if ft := played.get((*ids, key[0])):
            finish(rows, key, ft)
    write(rows)
    return rows


# ---------------------------------------------------------------- report
def tally(rows):
    """(finished, won, lost, profit per 100 staked where the price is known, how many had one). Returned stakes count as neither."""
    done = [r for r in rows if r["result"]]
    won, lost = (sum(w in r["result"] for r in done) for w in ("won", "lost"))
    paid = []
    for r in done:
        if r["price"]:
            share = float(outcome(r["bet"], *pair(r["ft"])))
            paid.append(share * (float(r["price"]) - 1) if share > 0 else share)
    return len(done), won, lost, 100 * sum(paid) / len(paid) if paid else None, len(paid)


def gut(rows):
    """(points to add to our chance when Surya backs a bet, finished calls, won, expected). Learned from Surya's calls that carry our chance.

    0 until GUT_FROM calls have finished. After that it is how far they beat our chances, pulled towards 0 while there are few."""
    done = [r for r in rows if r["who"] == "surya" and r["chance"] and r["result"] not in ("", "returned")]
    won, expected = sum("won" in r["result"] for r in done), sum(float(r["chance"]) for r in done)
    lift = (won - expected) / (len(done) + GUT_PULL) if len(done) >= GUT_FROM else 0.0
    return max(-GUT_MOST, min(GUT_MOST, lift)), len(done), won, expected


def gut_line(rows):
    lift, n, won, expected = gut(rows)
    if n < GUT_FROM:
        return f"Surya's instinct has {n} of {GUT_FROM} finished calls it needs before it moves our numbers."
    return f"Surya's instinct: {won} of {n} calls won where we expected {expected:.0f}, so a bet Surya backs now counts {100 * lift:+.1f} points."


def line(name, rows):
    n, won, lost, profit, paid = tally(rows)
    rate = f"{won / (won + lost):.0%}" if won + lost else "-"
    return f"| {name} | {n} | {won} | {rate} | {f'{profit:+.0f} ({paid} with a price)' if paid else '-'} | {len(rows) - n} |"


def report(rows):
    """The scoreboard as Markdown lines, empty without calls."""
    if not rows:
        return []
    head = ["| Calls | Finished | Won | Win rate | Profit per ₹100 | Open |", "|---|---|---|---|---|---|"]
    names = {"surya": "Surya", "claude": "Claude", "model": "Football model"}
    before = [r for r in rows if not r["minute"]]
    of = lambda who, pool: [r for r in pool if r["who"] == who]
    out = ["## Scoreboard: who reads matches best?", "", *head]
    out += [line(f"{names[w]}, before kickoff", x) for w in WHO if (x := of(w, before))]
    out += [line(f"{names[w]}, live", x) for w in WHO if (x := [r for r in of(w, rows) if r["minute"]])]
    shared = set.intersection(*({match(r) for r in of(w, before) if r["result"]} for w in WHO))
    if shared:
        out += ["", f"On the {len(shared)} finished matches all three called:", "", *head]
        out += [line(names[w], [r for r in of(w, before) if match(r) in shared]) for w in WHO]
    tags = {}
    for r in of("surya", rows):
        for t in filter(None, (t.strip().lower() for t in r["tags"].split(","))):
            tags.setdefault(t, []).append(r)
    if tags:
        out += ["", "Surya's reasons, and how calls with each one did:", "", *head]
        out += [line(t, x) for t, x in sorted(tags.items(), key=lambda x: -len(x[1]))]
    return out + ["", gut_line(rows), "", f"Too early to judge anyone under {ENOUGH} finished calls each, or a reason under {TAG_ENOUGH}. Safer bet types win more often, "
                      "so read the win rate together with the profit."]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("add")
    for k in ("who", "home", "away", "league", "kickoff", "bet"):
        a.add_argument(f"--{k}", required=True)
    for k in ("minute", "score", "price", "chance", "tags", "why"):
        a.add_argument(f"--{k}", default="")
    for name, last in (("final", "score"), ("review", "text")):
        x = sub.add_parser(name)
        for k in ("home", "away", last):
            x.add_argument(k)
        x.add_argument("--day", help="date in IST, when the teams met more than once")
    sub.add_parser("nightly")
    sub.add_parser("report")
    a = ap.parse_args()
    rows = read()
    if a.command == "add":
        call = {k: getattr(a, k) for k in ("who", "home", "away", "league", "bet", "minute", "score", "price", "chance", "tags", "why")}
        call |= {"kickoff_ist": a.kickoff, "made_ist": paper.now().astimezone(paper.IST).strftime(TIME)}
        try:
            new = add(rows, call, None if a.minute else football.Model())
        except ValueError as err:
            raise SystemExit(str(err))
        write(new)
        for r in new[len(rows):]:
            print(f"{r['who']}: {bet_name(r['bet'], r['home'], r['away'])}")
    elif a.command in ("final", "review"):
        keys = {match(r) for r in rows if match(r)[1:] == (paper.norm(a.home), paper.norm(a.away)) and (not a.day or match(r)[0] == a.day)}
        if len(keys) != 1:
            raise SystemExit("No such match on the scoreboard." if not keys else f"More than one match. Add --day: {', '.join(sorted(k[0] for k in keys))}")
        key = keys.pop()
        if a.command == "final":
            finish(rows, key, "{}-{}".format(*pair(a.score)))
        else:
            for r in rows:
                if match(r) == key:
                    r["review"] = a.text
        write(rows)
    else:
        print("\n".join(report(nightly() if a.command == "nightly" else rows)) or "No calls yet.")


if __name__ == "__main__":
    main()
