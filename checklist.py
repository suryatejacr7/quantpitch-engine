"""Surya's checklist on every match of a day, for both teams alike. Free ESPN data, no odds requests, no key.

  python checklist.py                          every match from now to 9 AM IST tomorrow, or for the 24 hours after --date
  python checklist.py --date 2026-12-27        the football day of 27 December: 9 AM to 9 AM IST
  python checklist.py --only Rangers,Celtic    only matches with these teams
  python checklist.py --leagues E0,E1          only these leagues
  python checklist.py --brief                  one line per match, nothing else

The points, for each team: 1 strength (football model), 2 form, 3 meetings, 4 home or away record, 5 need (table, what a win
changes, which rivals play and whether they can pass), 6 the opponent's own weakness. Then the bet types: win, Draw No Bet, both
teams to score, Double Chance. A tick is a fact, not a chance: the ticks sort the reading and never decide a bet.
Tested on 8,103 league favourites (50%+ in the football model) since July 2025, counting form, meetings, ground and weak opponent:
with all four they won 70%, with none 54%. The model already knew most of that. Only two cases did clearly worse than it said, and
those print "careful": no tick at all (said 58%, won 54%) and an opponent with two or more (said 56%, won 50%). Not tested against prices.
The UAE's top two divisions come from the UAE FA's own site: this season only and without the football model.
Line-ups, injuries, cup matches and the coach's plans aren't in here: match_sheet.py and a search by hand come after this list.
"""
import argparse
import csv
import json
import urllib.error
from collections import defaultdict
from datetime import datetime, timedelta

import football
import match_sheet as ms
from core import LIVE_LEAGUES
from paper import DATA_DIR, IST, iso, now
from small_board import UAE_LEAGUES, UAE_TIME, Emirates

TABLE_URL = "https://site.api.espn.com/apis/v2/sports/soccer/{}/standings"
MORE = {"EN5": "eng.5", "SC1": "sco.2"}      # leagues Surya bets on that the live board doesn't cover
NO_TABLE = {"FAC", "DFB", "KSC", "UECL", "ACL", "ACL2", "BRC", "LIB", "SUD", "ASC"}      # cups
LEAGUES = {**{c: s for c, s in LIVE_LEAGUES.items() if c not in NO_TABLE and s.count(".") <= 2}, **MORE}
UAE = {code: number for number, code in UAE_LEAGUES.items()}      # our code -> their competition number
YEARS = 5
FEW = 5                 # a record from fewer matches gets no tick
GOOD, POOR = 1.8, 1.2   # points a match
BREAK = timedelta(days=45)     # a longer gap than this in a team's matches is a new season
MISSING = "NOT FOUND"


# ---------------------------------------------------------------- facts from finished matches (used by the test as well)
def points(g, t):
    f, a = (g["hg"], g["ag"]) if g["h"] == t else (g["ag"], g["hg"])
    return 3 if f > a else 1 if f == a else 0


def ppg(games, t):
    return sum(points(g, t) for g in games) / len(games) if games else 0


def season_of(games):
    """The newest unbroken run of a team's matches. games are oldest first."""
    i = len(games) - 1
    while i > 0 and games[i]["at"] - games[i - 1]["at"] < BREAK:
        i -= 1
    return games[max(i, 0):]


def wdl(games, t):
    p = [points(g, t) for g in games]
    return p.count(3), p.count(1), p.count(0)


def facts(t, opp, home, past):
    """What one team brings. past[t] are its finished league matches, oldest first."""
    own = season_of(past[t])
    return {"season": own, "form": own[-6:], "venue": [g for g in own if (g["h"] == t) == home],
            "met": [g for g in past[t] if opp in (g["h"], g["a"])]}


def ticks(me, them, t, opp, chance, need):
    """{point: True, False or None when there's too little to say}."""
    w, _, l = wdl(me["met"], t)
    enough = lambda rows: len(rows) >= FEW
    return {
        "strong": None if chance is None else chance >= 0.5,
        "form": ppg(me["form"], t) >= GOOD if enough(me["form"]) else None,
        "meetings": w > l if len(me["met"]) >= 3 else None,
        "venue": ppg(me["venue"], t) >= GOOD if enough(me["venue"]) else None,
        "need": need,
        "weak opponent": ppg(them["form"], opp) <= POOR and ppg(them["venue"], opp) <= POOR if enough(them["form"]) and enough(them["venue"]) else None,
    }


def careful(mine, theirs):
    """Why a favourite may be weaker than its chance says, or ''. See the test at the top."""
    n, k = (sum(t[x] is True for x in ("form", "meetings", "venue", "weak opponent")) for t in (mine, theirs))
    return "form, meetings, ground and opponent don't back the favourite" if n == 0 else "the opponent has points of its own" if k >= 2 else ""


def both_scored(rows):
    return sum(g["hg"] > 0 and g["ag"] > 0 for g in rows)


def btts_chance(rate, a, b):
    """The league's own rate, moved 12% of the way to the two teams' last ten (tested on 168,795 matches)."""
    rows = a[-10:] + b[-10:]
    return rate + 0.12 * (both_scored(rows) / len(rows) - rate) if rows else rate


# ---------------------------------------------------------------- need
def climb(table, t, playing):
    """(tick, text): place, gaps, what a win changes and which close rivals play. table is {team: row}, playing {team: opponent}."""
    if t not in table:
        return None, f"table {MISSING}"
    me, rows = table[t], sorted(table.values(), key=lambda r: r["rank"])
    say = lambda r: f"{r['name']} {r['pts']}" + (f" (plays {playing[r['id']]})" if r["id"] in playing else " (no match)")
    above = [r for r in rows if r["rank"] < me["rank"] and r["pts"] - me["pts"] <= 3]
    below = [r for r in rows if r["rank"] > me["rank"] and me["pts"] - r["pts"] <= 3]
    text = f"{me['rank']} of {len(rows)}, {me['pts']} points in {me['played']}" + (f", {me['zone']}" if me["zone"] else "")
    if above:
        text += f"; a win can pass or join {', '.join(say(r) for r in above[-3:])}"
    if below:
        text += f"; can be caught by {', '.join(say(r) for r in below[:3])}"
    if not above and not below:
        text += "; nobody within 3 points either way"
    zones = {(r["zone"] or "mid-table").capitalize() for r in above + below} - {(me["zone"] or "mid-table").capitalize()}
    if zones:
        text += f"; a line is close: {', '.join(sorted(zones))}"
    return bool(above or below), text


# ---------------------------------------------------------------- bet types
def fits(names, p, btts):
    """[(chance, text)] of the bet types whose chance passes the rules in RESEARCH.md. Prices come later."""
    out = []
    if p:
        for i, k in ((0, 0), (1, 2)):
            if p[k] >= 0.6:
                out.append((p[k], f"{names[i]} to win"))
            elif p[k] >= 0.5:
                out.append((p[k] / (1 - p[1]), f"{names[i]} Draw No Bet"))
            elif 1 - p[2 - k] >= 0.72:
                out.append((1 - p[2 - k], f"{names[i]} or draw"))
    if btts >= 0.6:
        out.append((btts, "both teams to score"))
    return out


# ---------------------------------------------------------------- reading ESPN
def read(slug, start, end):
    """(finished matches oldest first, matches of the day, years that failed). ESPN allows whole years only."""
    years = range(start.year - YEARS, end.year + 1)
    pages = ms.many(lambda y: ms.get(f"{slug}/scoreboard", dates=y, limit=1000).get("events", []), years)
    done, today, seen = [], [], set()
    for e in (e for page in pages for e in page or []):
        comp = e["competitions"][0]
        side = {c["homeAway"]: c for c in comp["competitors"]}
        if e["id"] in seen or set(side) != {"home", "away"}:
            continue
        seen.add(e["id"])
        g = {"at": iso(e["date"]), "h": side["home"]["team"]["id"], "a": side["away"]["team"]["id"],
             "home": side["home"]["team"]["displayName"], "away": side["away"]["team"]["displayName"], "neutral": comp.get("neutralSite", False)}
        kind = comp["status"]["type"]
        if kind.get("completed") and kind.get("name") in ("STATUS_FULL_TIME", "STATUS_FINAL") and g["at"] < start:
            done.append({**g, "hg": int(side["home"]["score"]), "ag": int(side["away"]["score"])})
        elif start <= g["at"] < end and kind.get("name") not in ("STATUS_POSTPONED", "STATUS_CANCELED"):
            today.append(g)
    return sorted(done, key=lambda g: g["at"]), sorted(today, key=lambda g: g["at"]), [y for y, p in zip(years, pages) if p is None]


def read_uae(start, end):
    """{code: (finished matches oldest first, matches of the day)} for the UAE's top two divisions, this season."""
    first = datetime(start.year if start.month >= 7 else start.year - 1, 7, 1)
    out = {code: ([], []) for code in UAE}
    for m in Emirates().matches(first, end.astimezone(UAE_TIME)):
        done, today = out[UAE_LEAGUES[m["competition_id"]]]
        g = {"at": datetime.strptime(m["time"], "%Y-%m-%d %I:%M %p").replace(tzinfo=UAE_TIME), "h": m["club1"], "a": m["club2"],
             "home": m["club1"], "away": m["club2"], "neutral": False}
        if g["at"] >= start:
            today += [g] if g["at"] < end else []
        elif m.get("status_id") in ("4", "5", "6") and m.get("team1_score") not in (None, ""):
            done.append({**g, "hg": int(m["team1_score"]), "ag": int(m["team2_score"])})
    return {code: tuple(sorted(rows, key=lambda g: g["at"]) for rows in pair) for code, pair in out.items()}


def table_from(games):
    """A league table worked out from the results, for leagues whose table can't be read."""
    out = {}
    for g in games:
        for t in (g["h"], g["a"]):
            r = out.setdefault(t, {"id": t, "name": t, "group": 0, "pts": 0, "played": 0, "zone": "", "diff": 0, "scored": 0})
            mine, theirs = (g["hg"], g["ag"]) if t == g["h"] else (g["ag"], g["hg"])
            r["pts"], r["played"], r["diff"], r["scored"] = r["pts"] + points(g, t), r["played"] + 1, r["diff"] + mine - theirs, r["scored"] + mine
    for n, r in enumerate(sorted(out.values(), key=lambda r: (-r["pts"], -r["diff"], -r["scored"])), 1):
        r["rank"] = n
    return out


def read_table(slug):
    """{team id: row}. A split league gives one table per group, and rivals count inside the group only."""
    r = ms.requests.get(TABLE_URL.format(slug), timeout=12)
    r.raise_for_status()
    out = {}
    for n, group in enumerate(r.json().get("children", [])):
        for e in group["standings"]["entries"]:
            v = {s["name"]: s.get("value") or 0 for s in e["stats"]}
            out[e["team"]["id"]] = {"id": e["team"]["id"], "name": e["team"]["displayName"], "group": n, "rank": int(v.get("rank", 0)),
                                    "pts": int(v.get("points", 0)), "played": int(v.get("gamesPlayed", 0)), "zone": (e.get("note") or {}).get("description", "")}
    return out


def usable(table, games):
    """ESPN keeps showing last season's table for leagues it stopped covering, so it must fit the matches played."""
    return bool(table and games) and all(abs(table[t]["played"] - len(season_of([g for g in games if t in (g["h"], g["a"])]))) <= 3 for t in list(table)[:4])


def saved_btts(model):
    """{(home id, away id): chance} from last night's forecast."""
    out, path = {}, DATA_DIR / "slate.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                p = (json.loads(r.get("more") or "{}").get("fair") or {}).get("btts")
                if p:
                    out[model.find(r["home"], r["league"]), model.find(r["away"], r["league"])] = p[0]
    return out


# ---------------------------------------------------------------- the list
def look(g, code, past, table, playing, rate, model, forecast):
    ids, names = (g["h"], g["a"]), (g["home"], g["away"])
    p = model.chances(*ids, code if code in LIVE_LEAGUES else "", g["neutral"])
    f = [facts(ids[i], ids[1 - i], i == 0, past) for i in (0, 1)]
    group = {t: r for t, r in table.items() if t in ids or r["group"] in {table[i]["group"] for i in ids if i in table}}
    needs = [climb(group, t, playing) for t in ids]
    t = [ticks(f[i], f[1 - i], ids[i], ids[1 - i], p and p[2 * i], needs[i][0]) for i in (0, 1)]
    btts = forecast.get(ids) or btts_chance(rate, f[0]["season"], f[1]["season"])
    bets = fits(names, p, btts)
    gap = sum(v is True for v in t[0].values()) - sum(v is True for v in t[1].values())
    if not p and abs(gap) >= 3:
        bets.append((0, f"{names[0 if gap > 0 else 1]} worth a look by hand, no model for this league"))
    fav = 0 if p and p[0] >= p[2] else 1
    doubt = careful(t[fav], t[1 - fav]) if p and p[2 * fav] >= 0.5 else ""
    return {"doubt": doubt, "g": g, "code": code, "ids": ids, "names": names, "p": p, "facts": f, "needs": needs, "ticks": t, "btts": btts,
            "btts_from": "saved forecast" if ids in forecast else "league rate and last ten", "fits": bets}


def count(t):
    known = [v for v in t.values() if v is not None]
    return f"{sum(known)} of {len(known)}"


def goals(rows, t):
    if not rows:
        return MISSING
    gf = [g["hg"] if g["h"] == t else g["ag"] for g in rows]
    ga = [g["ag"] if g["h"] == t else g["hg"] for g in rows]
    w, d, l = wdl(rows, t)
    return (f"{w}W {d}D {l}L, goals {sum(gf)}-{sum(ga)}, scored in {sum(x > 0 for x in gf)} of {len(rows)}, "
            f"conceded in {sum(x > 0 for x in ga)}, both scored in {both_scored(rows)}")


def headline(m):
    best = "; ".join(f"{text} {c:.0%}" if c else text for c, text in m["fits"]) or "no bet type fits"
    return (f"{m['g']['at'].astimezone(IST):%H:%M} {m['code']} {m['names'][0]} v {m['names'][1]}: {best}. "
            f"Points {count(m['ticks'][0])} v {count(m['ticks'][1])}" + (f". Careful: {m['doubt']}" if m["doubt"] else ""))


def show(m):
    p, ids, names = m["p"], m["ids"], m["names"]
    print(f"\n## {headline(m)}")
    print(f"- Model: {names[0]} {p[0]:.0%}, draw {p[1]:.0%}, {names[1]} {p[2]:.0%}" if p else f"- Model: {MISSING}, too few matches",
          f"| both teams to score {m['btts']:.0%} ({m['btts_from']})")
    for i in (0, 1):
        f, t = m["facts"][i], ids[i]
        good, bad = ([k for k, v in m["ticks"][i].items() if v is x] for x in (True, False))
        print(f"- **{names[i]}** ({'home' if i == 0 else 'away'}). Yes: {', '.join(good) or 'none'}. No: {', '.join(bad) or 'none'}")
        print(f"  - Table: {m['needs'][i][1]}")
        print(f"  - Last {len(f['form'])}: {goals(f['form'], t)}")
        print(f"  - {'At home' if i == 0 else 'Away'}: {goals(f['venue'], t)}")
    met = m["facts"][0]["met"]
    line = "; ".join(f"{g['at']:%b %y} {g['home']} {g['hg']}-{g['ag']} {g['away']}" for g in met[:-7:-1])
    w, d, l = wdl(met, ids[0])
    print(f"- Meetings, league, since {now().year - YEARS}: " + (f"{w} {names[0]} wins, {d} draws, {l} {names[1]} wins, both scored in {both_scored(met)} of {len(met)}. {line}" if met else MISSING))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="YYYY-MM-DD, the 24 hours from 9 AM IST")
    ap.add_argument("--leagues", help="comma list of codes")
    ap.add_argument("--only", help="comma list of team names or parts of them")
    ap.add_argument("--brief", action="store_true")
    args = ap.parse_args()
    day = datetime.strptime(args.date, "%Y-%m-%d") if args.date else now().astimezone(IST) - timedelta(hours=9)
    nine = datetime(day.year, day.month, day.day, 9, tzinfo=IST)
    start, end = nine if args.date else now(), nine + timedelta(days=1)
    asked = args.leagues.upper().split(",") if args.leagues else [*LEAGUES, *UAE]
    if unknown := [c for c in asked if c not in LEAGUES and c not in UAE]:
        raise SystemExit(f"Unknown league {', '.join(unknown)}. Codes: {', '.join([*LEAGUES, *UAE])}")
    codes = [c for c in asked if c in LEAGUES]
    days = sorted({(start - timedelta(days=1)).strftime("%Y%m%d"), start.strftime("%Y%m%d"), end.strftime("%Y%m%d")})
    on = ms.many(lambda c: any(start <= iso(e["date"]) < end for d in days for e in ms.get(f"{LEAGUES[c]}/scoreboard", dates=d).get("events", [])), codes)
    if failed := [c for c, x in zip(codes, on) if x is None]:
        print(f"[!] ESPN gave no answer for {', '.join(failed)}: run again with --leagues")
    codes = [c for c, x in zip(codes, on) if x]
    want = [ms.norm(x) for x in (args.only or "").split(",") if x.strip()]
    model = football.Model()
    forecast, found = saved_btts(model), []
    leagues = []
    for code in codes:
        done, today, lost = read(LEAGUES[code], start, end)
        if lost:
            print(f"[!] {code}: no matches read for {', '.join(map(str, lost))}, so form or meetings may be incomplete")
        table = ms.many(read_table, [LEAGUES[code]])[0] or {}
        leagues.append((code, done, today, table if usable(table, done) else {}))
    if any(c in UAE for c in asked):
        try:
            leagues += [(code, done, today, table_from(done)) for code, (done, today) in read_uae(start, end).items() if code in asked and today]
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            print(f"[!] The UAE FA's site gave no answer ({e}): look the UAE up by hand")
    for code, done, today, table in leagues:
        past, playing = defaultdict(list), {}
        for g in done:
            past[g["h"]].append(g)
            past[g["a"]].append(g)
        for g in today:
            playing[g["h"]], playing[g["a"]] = f"{g['away']} at home", f"{g['home']} away"
        rate = both_scored(done[-380:]) / len(done[-380:]) if done else 0.52
        found += [look(g, code, past, table, playing, rate, model, forecast) for g in today
                  if not want or any(w in ms.norm(n) for w in want for n in (g["home"], g["away"]))]
    print(f"# Checklist, {start.astimezone(IST):%a %d %b %H:%M} to {end.astimezone(IST):%a %d %b %H:%M} IST: {len(found)} matches in {len(leagues)} leagues")
    print("League matches only. Not covered here, look up by hand: Thailand, Indonesia, Wales, Egypt, Tunisia, Morocco, all cups. Line-ups and injuries come later.")
    found.sort(key=lambda m: (not m["fits"], -max((c for c, _ in m["fits"]), default=0), m["g"]["at"]))
    for m in found:
        print("- " + headline(m)) if args.brief else show(m)


if __name__ == "__main__":
    main()
