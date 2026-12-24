"""Fact sheet for one match, layer by layer, from free ESPN data. No odds requests, no key.

  python match_sheet.py "Olympiacos" "AEK Athens"            before the match, without prices
  python match_sheet.py "Olympiacos" "AEK Athens" --price    also how the price has moved (Stage 2 only)
  python match_sheet.py "Olympiacos" "AEK Athens" --live     short version during the match
  add --league KSA when a name is shared (codes as in core.LIVE_LEAGUES); women's leagues need --league WSL or AUSW

Every layer prints what was found, or NOT FOUND and where to look, so a gap can't hide. The list at the end is what ESPN doesn't
have and has to be looked up by hand. Cups ESPN lacks still work when both clubs play in a covered league, but matches in those
cups are then missing from form and rest.
The case at the end turns the facts into reasons (case.py), for the likelier winner or the team given with --back home or --back away.
It never says bet or skip: see Football/ARCHITECTURE.md in MD_Setup.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from statistics import mean

import requests

import case
import football
from core import LIVE_LEAGUES
from live_train import before_kickoff, odds_rows
from paper import ESPN_URL, IST, iso, norm, now

RECENT = 6              # matches read in detail
REGULAR = 4             # starts in those that make a player a regular
SEASONS = 5             # how far back meetings go
AHEAD = timedelta(days=10)     # a meeting later than this is another match
WOMEN = {"WSL", "AUSW"}      # same club names as the men's teams
MISSING = "NOT FOUND"
BY_HAND = [
    ("Team news", "injuries, suspensions, doubts: club site and two local reports, with their time"),
    ("Coach", "what the coach said about rotation, fitness and approach"),
    ("Need", "what each side needs tonight, and what match comes next"),
    ("Chance quality", "xG for and against, home and away: FotMob team stats, FootyStats league xG page"),
    ("Style match-up", "how each side attacks and defends, and who that suits: two previews, checked against the style line above"),
    ("Referee", "name, cards and penalties per match: local report or Sofascore"),
    ("Weather and pitch", "at kickoff, in the stadium's city: yr.no; surface only if it matters"),
]


def get(path, **params):
    r = requests.get(f"{ESPN_URL}/{path}", params=params, timeout=12)
    r.raise_for_status()
    return r.json()


def many(f, items):
    """f over items at once; a failed request gives None."""
    def one(x):
        try:
            return f(x)
        except (requests.RequestException, ValueError, KeyError):
            return None
    with ThreadPoolExecutor(12) as pool:
        return list(pool.map(one, items))


# ---------------------------------------------------------------- reading ESPN
def find_teams(name, lists):
    """{team id: (name, [league codes])} for an exact name, else for a part of a name."""
    exact, part, want = {}, {}, norm(name)
    for code, teams in lists.items():
        for t in teams:
            names = {norm(t.get(k) or "") for k in ("displayName", "shortDisplayName", "name", "location")} - {""}
            into = exact if want in names else part if any(want in n for n in names) else None
            if into is not None:
                into.setdefault(t["id"], (t["displayName"], []))[1].append(code)
    return exact or part


def parse_game(e, team_id):
    """One schedule entry from this team's side, or None. gf and ga are None before the match."""
    c = e["competitions"][0]
    try:
        me = next(x for x in c["competitors"] if x["id"] == team_id)
        other = next(x for x in c["competitors"] if x["id"] != team_id)
    except StopIteration:
        return None
    goals = lambda x: int(float(x["score"]["displayValue"])) if isinstance(x.get("score"), dict) else None
    return {"id": e["id"], "at": iso(e["date"]), "slug": e.get("league", {}).get("slug", ""),
            "home": me["homeAway"] == "home", "neutral": bool(c.get("neutralSite")), "opp_id": other["id"],
            "opp": other["team"]["displayName"], "gf": goals(me), "ga": goals(other),
            "season": e.get("season", {}).get("displayName", ""),
            "done": c.get("status", {}).get("type", {}).get("completed", False),
            "city": (c.get("venue") or {}).get("address", {}).get("city", ""), "venue": (c.get("venue") or {}).get("fullName", "")}


def schedule(team_id):
    """(finished matches, newest first, without friendlies; coming matches, soonest first)."""
    past, coming = many(lambda p: get(f"all/teams/{team_id}/schedule", **p)["events"], [{}, {"fixture": "true"}])
    games = {g["id"]: g for e in [*(past or []), *(coming or [])] if (g := parse_game(e, team_id))}
    games = [g for g in games.values() if "friendly" not in g["slug"]]
    return (sorted((g for g in games if g["done"] and g["gf"] is not None), key=lambda g: g["at"], reverse=True),
            sorted((g for g in games if not g["done"]), key=lambda g: g["at"]))


def old_meetings(team_id, opp_id, past):
    """Finished matches between the two from this team's side, newest first, over the last SEASONS seasons."""
    years = [{"season": now().year - n} for n in range(SEASONS + 1)]
    seasons = many(lambda p: get(f"all/teams/{team_id}/schedule", **p)["events"], years)
    games = {g["id"]: g for e in (e for s in seasons for e in s or []) if (g := parse_game(e, team_id))}
    games.update({g["id"]: g for g in past})
    return sorted((g for g in games.values() if g["opp_id"] == opp_id and g["done"] and g["gf"] is not None and "friendly" not in g["slug"]),
                  key=lambda g: g["at"], reverse=True)


def stats_of(summary, team_id):
    """({name: number} for the team, the same for its opponent); empty when ESPN has none."""
    mine, other = {}, {}
    for t in (summary or {}).get("boxscore", {}).get("teams", []):
        into = mine if t["team"]["id"] == team_id else other
        for s in t.get("statistics", []):
            try:
                into[s["name"]] = float(s["displayValue"])
            except (ValueError, KeyError):
                pass
    return mine, other


def starters(summary, team_id):
    """({player id: name}, bench {id: name}, formation) or three empty values when the line-up isn't out."""
    for r in (summary or {}).get("rosters", []):
        if r["team"]["id"] == team_id:
            players = r.get("roster") or []
            pick = lambda on: {p["athlete"]["id"]: p["athlete"]["displayName"] for p in players if bool(p.get("starter")) == on}
            return (pick(True), pick(False), r.get("formation") or "") if any(p.get("starter") for p in players) else ({}, {}, "")
    return {}, {}, ""


def leaders(summary, team_id):
    """{"goals": [(id, name, number)], "assists": [...]} for the season, top three of each."""
    out = {}
    for t in (summary or {}).get("leaders", []):
        if t["team"]["id"] == team_id:
            for kind, key in (("goals", "goalsLeaders"), ("assists", "assistsLeaders")):
                rows = next((x["leaders"] for x in t.get("leaders", []) if x["name"] == key), [])
                out[kind] = [(x["athlete"]["id"], x["athlete"]["displayName"], x["displayValue"].split(": ")[-1]) for x in rows[:3]]
    return out


# ---------------------------------------------------------------- facts in words
def record(games):
    if not games:
        return MISSING
    w, d, l = (sum(f(g["gf"], g["ga"]) for g in games) for f in (lambda a, b: a > b, lambda a, b: a == b, lambda a, b: a < b))
    return (f"{w}W {d}D {l}L in {len(games)}, scores {mean(g['gf'] for g in games):.1f} and concedes {mean(g['ga'] for g in games):.1f} a game")


def form(games):
    out = []
    for g in games:
        r = "W" if g["gf"] > g["ga"] else "D" if g["gf"] == g["ga"] else "L"
        out.append(f"{r} {g['gf']}-{g['ga']} {'v' if g['home'] or g['neutral'] else 'at'} {g['opp']} ({g['at']:%d %b})")
    return "; ".join(out) or MISSING


def goal_habits(games):
    if not games:
        return MISSING
    n = len(games)
    count = lambda f: sum(map(f, games))
    return (f"last {n}: both scored {count(lambda g: g['gf'] > 0 < g['ga'])}, over 2.5 {count(lambda g: g['gf'] + g['ga'] > 2)}, "
            f"clean sheets {count(lambda g: g['ga'] == 0)}, failed to score {count(lambda g: g['gf'] == 0)}")


def scorelines(games, n=6):
    """The last n scores as a list with how often both scored, for one kind of match (home, away, meetings)."""
    games = games[:n]
    if not games:
        return MISSING
    scores = ", ".join(f"{g['gf']}-{g['ga']}" for g in games)
    return (f"{scores}; both scored {sum(g['gf'] > 0 < g['ga'] for g in games)} of {len(games)}, "
            f"over 2.5 {sum(g['gf'] + g['ga'] > 2 for g in games)}")


def over_season(games):
    """League goals in the first and second half of the season so far. games: newest first."""
    if len(games) < 6:
        return f"{MISSING}, under six league games"
    early, late = games[len(games) // 2:], games[:len(games) // 2]
    say = lambda x: f"{sum(g['gf'] for g in x)} scored and {sum(g['ga'] for g in x)} conceded in {len(x)}"
    return f"first {say(early)}; latest {say(late)}"


def average(pairs, name):
    """(for, against) over the matches that have this number, or None."""
    rows = [(a[name], b[name]) for a, b in pairs if name in a and name in b]
    return (mean(a for a, _ in rows), mean(b for _, b in rows), len(rows)) if rows else None


def chances(pairs):
    shots, on = average(pairs, "totalShots"), average(pairs, "shotsOnTarget")
    if not shots or not on or not shots[0] + shots[1]:
        return MISSING
    return f"last {shots[2]}: shots {shots[0]:.1f} for, {shots[1]:.1f} against; on target {on[0]:.1f} for, {on[1]:.1f} against (shots, not xG)"


def style(pairs):
    parts = []
    if (x := average(pairs, "possessionPct")):
        parts.append(f"possession {x[0]:.0f}%")
    rows = [100 * a["totalLongBalls"] / a["totalPasses"] for a, _ in pairs if a.get("totalPasses") and "totalLongBalls" in a]
    if rows:
        parts.append(f"long balls {mean(rows):.0f}% of passes")
    for name, word in (("totalCrosses", "crosses"), ("wonCorners", "corners"), ("foulsCommitted", "fouls"), ("yellowCards", "yellow cards")):
        if (x := average(pairs, name)):
            parts.append(f"{word} {x[0]:.0f}" if name != "yellowCards" else f"{word} {x[0]:.1f}")
    return ", ".join(parts) or MISSING


def rest(past, coming, at):
    """Days of rest, recent load and the next match, around kickoff."""
    before = [g for g in past if g["at"] < at]
    if not before:
        return MISSING
    last = before[0]
    text = (f"{(at - last['at']).total_seconds() / 86400:.0f} days since {last['opp']} ({'home' if last['home'] else 'away'}); "
            f"{sum(at - g['at'] <= timedelta(days=14) for g in before)} in the last 14 days")
    after = next((g for g in coming if g["at"] > at + timedelta(hours=3)), None)
    return text + (f"; next {after['opp']} in {(after['at'] - at).total_seconds() / 86400:.0f} days ({after['slug']})" if after else "; next match " + MISSING)


def regulars(lineups):
    """{player id: (name, starts)} for players who started at least REGULAR of the recent matches."""
    starts, names = Counter(), {}
    for xi in lineups:
        starts.update(xi.keys())
        names.update(xi)
    return {p: (names[p], n) for p, n in starts.most_common() if n >= REGULAR}


def key_players(xi, bench, usual, top, seen):
    """What the confirmed line-up means, or who to look for when it isn't out."""
    main = {p: f"{name} ({n} {kind})" for kind in ("assists", "goals") for p, name, n in top.get(kind, [])}
    lines = [f"top scorers {', '.join(f'{b} {c}' for _, b, c in top.get('goals', [])) or MISSING}; "
             f"assists {', '.join(f'{b} {c}' for _, b, c in top.get('assists', [])) or MISSING}"]
    if not usual:
        lines.append(f"regular starters {MISSING}")
    if not xi:
        lines.append("line-up not out yet" + (f"; look for: {', '.join(name for name, _ in usual.values())}" if usual else ""))
        return lines
    where = lambda p: "on the bench" if p in bench else "not in the squad"
    lines.append("starting: " + ", ".join(xi.values()))
    out = [f"{name} ({n} of last {seen} starts, {where(p)})" for p, (name, n) in usual.items() if p not in xi]
    lines += [f"regulars missing: {', '.join(out) or 'none'}"] if usual else []
    out = [f"{t}, {where(p)}" for p, t in main.items() if p not in xi]
    lines.append(f"top scorers or creators not starting: {', '.join(out) or ('none' if main else MISSING)}")
    return lines


def decimal(american):
    try:
        n = float(str(american).replace("EVEN", "100"))
        return 1 + (n / 100 if n > 0 else 100 / -n)
    except (ValueError, ZeroDivisionError):
        return None


def price_move(summary, names):
    """How one bookmaker's price moved from opening to now."""
    for p in (summary or {}).get("pickcenter") or []:
        line, out = p.get("moneyline") or {}, []
        for side, name in zip(("home", "draw", "away"), (names[0], "Draw", names[1])):
            x = line.get(side) or {}
            a, b = (decimal((x.get(k) or {}).get("odds")) for k in ("open", "close"))
            if a and b:
                out.append(f"{name} {a:.2f} to {b:.2f}")
        if out:
            return f"{p['provider']['name']}, opening to now: " + ", ".join(out)
    return MISSING


def table_line(summary, team_id):
    for g in (summary or {}).get("standings", {}).get("groups", []):
        rows = g["standings"]["entries"]
        for e in rows:
            if e["id"] == team_id:
                s = {x["name"]: x.get("displayValue") for x in e["stats"]}
                return f"{s.get('rank')} of {len(rows)}, {s.get('points')} points from {s.get('gamesPlayed')} games, goal difference {s.get('pointDifferential')}"
    return MISSING


def meetings(games, names):
    """Lines on past meetings from the home side's view: everywhere, then at this ground."""
    if not games:
        return [f"**Meetings, last {SEASONS} seasons:** {MISSING}"]
    out = []
    for title, rows in ((f"Meetings, last {SEASONS} seasons", games[:10]), (f"Of those, at {names[0]}", [g for g in games if g["home"] and not g["neutral"]][:6])):
        w, l = sum(g["gf"] > g["ga"] for g in rows), sum(g["gf"] < g["ga"] for g in rows)
        out.append(f"**{title} ({names[0]} goals first):** " + (f"{w} {names[0]} wins, {len(rows) - w - l} draws, {l} {names[1]} wins. "
                   f"{scorelines(rows, len(rows))}. Newest {rows[0]['at']:%d %b %Y}, oldest {rows[-1]['at']:%d %b %Y}" if rows else MISSING))
    return out


def football_lines(names, ids, game, summary, model):
    """The football model's chances, and a warning without prices when the bookmakers see the match very differently."""
    code = next((c for c, slug in LIVE_LEAGUES.items() if game and slug == game["slug"]), "")
    p = model.chances(*ids, code, bool(game and game["neutral"]))
    if not p:
        return [f"**Football model:** {MISSING}, too few matches to rate these teams"]
    out = [f"**Football model (results and shots only):** {names[0]} {p[0]:.0%}, draw {p[1]:.0%}, {names[1]} {p[2]:.0%}. It can't see injuries, rotation or need"]
    fair = before_kickoff(odds_rows(summary or {}))
    if not fair:
        return out + [f"**Check against the bookmakers:** {MISSING}"]
    side = football.warning(p, fair)
    return out + [f"**WARNING:** the bookmakers rate {names[0 if side == 0 else 1]} much lower than the model does. Find out why (injuries, resting players, "
                  "need) before backing them" if side is not None else "**Check against the bookmakers:** no big disagreement"]


# ---------------------------------------------------------------- the sheets
def print_live(summary, names, ids):
    comp = summary["header"]["competitions"][0]
    if comp["status"]["type"].get("state") == "pre":
        return print(f"{names[0]} v {names[1]} has not started.")
    side = {c["homeAway"]: c for c in comp["competitors"]}
    print(f"# LIVE: {names[0]} {side['home'].get('score', '?')}-{side['away'].get('score', '?')} {names[1]}, "
          f"{comp['status'].get('displayClock') or ''} {comp['status']['type'].get('description', '')}")
    a, b = stats_of(summary, ids[0])
    for name, word in (("totalShots", "Shots"), ("shotsOnTarget", "On target"), ("wonCorners", "Corners"),
                       ("possessionPct", "Possession %"), ("redCards", "Red cards"), ("yellowCards", "Yellow cards")):
        print(f"- {word}: {a[name]:g} v {b[name]:g}" if name in a and name in b else f"- {word}: {MISSING}")
    big = [e for e in summary.get("keyEvents") or [] if any(w in e["type"]["text"] for w in ("Goal", "Red", "Substitution", "Penalty"))]
    print("- Latest events: " + ("; ".join(f"{e.get('clock', {}).get('displayValue', '')} {e.get('text') or e['type']['text']}" for e in big[-6:]) or "none"))
    print("Next: Quick live check for BET, FAIR or SKIP. ESPN can run a minute or two late, so check the score on Dafabet.")


def choose(name, found):
    if len(found) == 1:
        return next(iter(found))
    if not found:
        raise SystemExit(f"{name}: no such team in the covered leagues. Try another spelling or --league, or look everything up by hand.")
    raise SystemExit(f"{name} could be: " + "; ".join(f"{n} ({', '.join(c)})" for n, c in found.values()) + ". Use the full name or --league.")


def pair(home, away, lists):
    """Ids of the two teams. A shared name is settled by a league both play in, when only one pair fits."""
    a, b = find_teams(home, lists), find_teams(away, lists)
    if len(a) > 1 or len(b) > 1:
        fits = [(x, y) for x in a for y in b if x != y and set(a[x][1]) & set(b[y][1])]
        if len(fits) == 1:
            return (*fits[0], a[fits[0][0]][0], b[fits[0][1]][0])
    x, y = choose(home, a), choose(away, b)
    return x, y, a[x][0], b[y][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("home")
    ap.add_argument("away")
    ap.add_argument("--league", help="comma list of codes, e.g. KSA")
    ap.add_argument("--price", action="store_true", help="show how the price moved (Stage 2)")
    ap.add_argument("--back", choices=("home", "away"), help="the team to make the case for (default: the likelier winner)")
    ap.add_argument("--live", action="store_true", help="short version for a match in play")
    args = ap.parse_args()
    codes = args.league.upper().split(",") if args.league else [c for c in LIVE_LEAGUES if c not in WOMEN]
    if unknown := [c for c in codes if c not in LIVE_LEAGUES]:
        raise SystemExit(f"Unknown league {', '.join(unknown)}. Codes: {', '.join(LIVE_LEAGUES)}")
    found = many(lambda c: [t["team"] for t in get(f"{LIVE_LEAGUES[c]}/teams")["sports"][0]["leagues"][0]["teams"]], codes)
    if failed := [c for c, t in zip(codes, found) if t is None]:
        print(f"[!] No team list for {', '.join(failed)}")
    h, a, home, away = pair(args.home, args.away, {c: t for c, t in zip(codes, found) if t})
    names, ids = (home, away), (h, a)
    plans = [schedule(i) for i in ids]
    games = sorted((g for g in [*plans[0][0], *plans[0][1]] if g["opp_id"] == a and -timedelta(hours=4) < g["at"] - now() < AHEAD), key=lambda g: g["at"])
    game = games[0] if games else None
    summary = many(lambda g: get(f"{g['slug']}/summary", event=g["id"]), [game])[0] if game else None
    if args.live:
        if not summary:
            raise SystemExit("ESPN doesn't have this match. Type it into Quick live check by hand.")
        return print_live(summary, names, ids)

    at = game["at"] if game else now()
    print(f"# {home} v {away}")
    print(f"{at.astimezone(IST):%a %d %b %H:%M} IST, {game['slug']}, {game['venue']}, {game['city']}" + (" (neutral ground)" if game["neutral"] else "")
          if game else f"Match itself: {MISSING} on ESPN, so line-ups and kickoff by hand. Team facts below are up to now, so check rest days yourself.")
    print(f"Read {now().astimezone(IST):%d %b %H:%M} IST from ESPN. Scores of cup ties include extra time. "
          "Cups ESPN lacks (Greek, Turkish and Emperor Cup, Saudi Super Cup) are missing from form, rest and meetings.\n")
    model, orders, missing, cup = football.Model(), [], [], []
    print("- " + "\n- ".join(football_lines(names, ids, game, summary, model)) + "\n")
    for team, i, (past, coming) in zip(names, ids, plans):
        past = [g for g in past if g["at"] < at]
        league = Counter(g["slug"] for g in past if g["slug"] in {LIVE_LEAGUES[c] for c in LIVE_LEAGUES}).most_common(1)
        slug = league[0][0] if league else ""
        own = [g for g in past if g["slug"] == slug]
        own = [g for g in own if g["season"] == own[0]["season"]]      # newest first
        recent = past[:RECENT]
        details = many(lambda g: get(f"{g['slug']}/summary", event=g["id"]), recent)
        pairs = [x for x in (stats_of(d, i) for d in details) if x[0]]
        orders.append([x for g, d in zip(recent, details) if (x := case.goal_order(d, i, g["gf"], g["ga"])) is not None])
        lineups = [x for x in (starters(d, i)[0] for d in details) if x]
        if game and game["slug"] == slug and leaders(summary, i).get("goals"):
            base = summary
        else:                       # the club's next league match has the table and the season's top scorers (gone once a match starts)
            base = many(lambda g: get(f"{g['slug']}/summary", event=g["id"]), [g for g in coming if g["slug"] == slug and g["at"] > at][:1])
            base = base[0] if base else None
        print(f"## {team}")
        print(f"- **Table** ({slug or 'league ' + MISSING}): {table_line(base, i)}")
        for where, there in (("At home", True), ("Away", False)):
            rows = [g for g in own if g["home"] == there and not g["neutral"]]
            print(f"- **{where}, league:** {record(rows)}. Newest first: {scorelines(rows)}")
        print(f"- **Goals over the season, league:** {over_season(own)}")
        print(f"- **Form, all competitions:** {form(recent)}")
        print(f"- **Goal habits:** {goal_habits(past[:10])}")
        print(f"- **Chances:** {chances(pairs)}")
        print(f"- **Style:** {style(pairs)}")
        print(f"- **Rest and load:** {rest(past, coming, at)}")
        xi, bench, shape = starters(summary, i)
        usual = regulars(lineups)
        missing.append(len(set(usual) - set(xi)) if xi and usual else None)
        cup.append(bool(game and slug and game["slug"] != slug))
        players = key_players(xi, bench, usual, leaders(base, i), len(lineups))
        print(f"- **Key players{f' ({shape})' if shape else ''}:** " + "\n  - ".join(players) + "\n")
    print("## Both\n- " + "\n- ".join(meetings(old_meetings(h, a, [g for g in plans[0][0] if g["at"] < at]), names)))
    p = model.chances(*ids, neutral=bool(game and game["neutral"]))
    k = {"home": 0, "away": 1}.get(args.back, 1 if p and p[2] > p[0] else 0)
    if args.back or p:
        before = [[g for g in past if g["at"] < at] for past, _ in plans]
        rating = {t: x["elo"] for t, x in model.ratings.team.items()}
        print(f"\n## The case for {names[k]}\n- " + "\n- ".join(case.lines(names[k], names[1 - k], before[k], before[1 - k], rating, ids[1 - k], orders[k], missing[k], cup[k])))
    else:
        print("\n## The case\nThe football model can't pick a stronger team. Run again with --back home or --back away.")
    if args.price:
        print(f"- **Price movement:** {price_move(summary, names)}")
    print("\n## Look up by hand (write NOT FOUND if it can't be found)")
    for what, how in BY_HAND:
        print(f"- [ ] **{what}:** {how}")


if __name__ == "__main__":
    main()
