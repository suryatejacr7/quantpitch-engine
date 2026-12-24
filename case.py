"""The football case for and against a team, in sentences. match_sheet.py prints it.

A win bet fails in one of two ways: the team doesn't score enough, or the other side does score. Both leave marks in the last ten
matches, so each gets a plain answer (yes, unclear, doubtful) with the numbers behind it. Together they name the kind of match and the
bet type that fits. The limits come from 10,668 favourites in ten leagues, 2020-26 (test in the project files, v7_research/routes.py):

  favourite scores, opponent quiet     won 73%, drew 16%, both scored 49%
  favourite scores, opponent scores    won 63%, drew 23%, both scored 57%
  goals in doubt                       won 58-64%, drew 23-24%

Missing players come from 17,779 favourites, 2023-26 (v7_research/line2.py): what a changed team really cost, against the football model.
Bookmakers know these facts too: they choose the bet type and explain the danger, but are no proof of a good price.
"""
LAST = 10                   # matches looked at
ENOUGH = 8                  # fewer than this and there is no answer
SCORES, DOUBT = 17, 14      # scored in + opponent conceded in, out of 20: at least, at most
OPEN, QUIET = 15, 11        # opponent scored in + team conceded in, out of 20: at least, at most
CLASS = 60                  # rating points that make an opponent clearly stronger or weaker

SHAPES = {
    ("yes", "no"): ("They should score and the other side seldom does.", "the straight win"),
    ("yes", "yes"): ("They should score, but so should the other side.", "both teams to score, or Draw No Bet on the stronger team"),
    ("yes", "unclear"): ("They should score. A clean sheet is less sure.", "the straight win if the line-up is strong, otherwise Draw No Bet"),
    ("doubtful", "no"): ("Few goals are likely, so one chance can decide it.", "Draw No Bet"),
    ("doubtful", "yes"): ("They may not score enough, and the other side usually does.", "none on this team"),
    ("doubtful", "unclear"): ("Their goals are in doubt.", "Draw No Bet at most"),
    ("unclear", "no"): ("The other side seldom scores, so one goal may be enough.", "the straight win, or Draw No Bet when a draw would suit the opponent"),
    ("unclear", "yes"): ("Both sides can score, and neither is reliable.", "Draw No Bet, or both teams to score"),
    ("unclear", "unclear"): ("No clear pattern in the goals.", "Draw No Bet; team news has to make the case"),
}


def count(games, rule):
    return sum(bool(rule(g)) for g in games)


def answers(mine, other):
    """({"scores": ..., "opponent": ...}, the four counts), or None with too few matches. Games: newest first, own goals as gf."""
    mine, other = mine[:LAST], other[:LAST]
    if min(len(mine), len(other)) < ENOUGH:
        return None
    n = {"scored": count(mine, lambda g: g["gf"]), "conceded": count(mine, lambda g: g["ga"]),
         "they scored": count(other, lambda g: g["gf"]), "they conceded": count(other, lambda g: g["ga"])}
    of20 = lambda a, b: 10 * n[a] / len(mine) + 10 * n[b] / len(other)
    go, come = of20("scored", "they conceded"), of20("conceded", "they scored")
    return {"scores": "yes" if go >= SCORES else "doubtful" if go <= DOUBT else "unclear",
            "opponent": "yes" if come >= OPEN else "no" if come <= QUIET else "unclear"}, n


def _of(n, total):
    return ("That was" if total == 1 else "All of them were") if n == total else f"{n} of those {total} {'was' if n == 1 else 'were'}"


def company(games, rating, today, name):
    """Who the team dropped points against, measured against today's opponent; None when nothing can be said."""
    bad = [g for g in games[:LAST] if g["gf"] <= g["ga"]]
    known = [g for g in bad if g["opp_id"] in rating]
    if today not in rating or not known:
        return None
    harder = [g for g in known if rating[g["opp_id"]] >= rating[today] + CLASS]
    easier = [g for g in known if rating[g["opp_id"]] <= rating[today] - CLASS]
    text = f"{name} failed to win {len(bad)} of their last {min(len(games), LAST)}. "
    if len(harder) > len(known) / 2:
        return text + f"{_of(len(harder), len(known))} against clearly stronger teams (by our ratings) than today's opponent, so the form looks worse than it is."
    if easier:
        worst = min(easier, key=lambda g: g["gf"] - g["ga"])
        return text + f"{_of(len(easier), len(known))} against clearly weaker teams (by our ratings) than today's opponent, such as {worst['gf']}-{worst['ga']} against {worst['opp']}. That is a real warning."
    return text + "Those opponents were about as strong as today's, so take the form at face value."


def goal_order(summary, team_id, gf, ga):
    """[1 own goal, -1 conceded, ...] in order, or None when the feed doesn't add up to the score."""
    try:
        plays = summary["header"]["competitions"][0].get("details") or []
    except (KeyError, IndexError, TypeError):
        return None
    goals = [p for p in plays if p.get("scoringPlay") and not p.get("shootout")]
    out = [1 if str((p.get("team") or {}).get("id")) == str(team_id) else -1 for p in goals]
    return out if (out.count(1), out.count(-1)) == (gf, ga) else None


def leads(orders, name):
    """How the team did after going ahead and after falling behind. orders: goal_order() of recent matches."""
    ahead = held = behind = back = 0
    for order in orders:
        score, seen = 0, set()
        for g in order:
            score += g
            seen.add((score > 0) - (score < 0))
        ahead, held = ahead + (1 in seen), held + (1 in seen and score > 0)
        behind, back = behind + (-1 in seen), back + (-1 in seen and score >= 0)
    if not orders:
        return None
    part = lambda n, yes, word, none: none if not n else f"{word} {yes} of {n}"
    return (f"In {len(orders)} recent matches {name} " + part(ahead, held, "led and won", "never led") + ", and "
            + part(behind, back, "came back from behind to win or draw in", "were never behind") + ".")


def changed_team(missing, cup):
    """(points to take off the football model's chance, words) for this many regulars not starting."""
    if cup:
        return 0, ("Changes are normal in cups. Past cup favourites with four or more regulars missing won as often as expected (624 matches), "
                   "so changes alone are no reason to leave the bet. A youth team is.")
    if missing <= 3:
        return 0, "That is normal: up to three regulars out made no difference in past league matches, even without the top scorer."
    if missing <= 5:
        return 3, "Take 3 points off the chance: past favourites like this won a little less often than expected."
    return 7, "Take at least 7 points off and leave the win bet unless the case is still clear: past favourites like this won only about 54 in 100 (692 matches), where 61 was expected."


def lines(name, other, mine, theirs, rating=None, other_id=None, orders=(), missing=None, cup=False):
    """The case for `name` against `other`, as markdown list items."""
    found = answers(mine, theirs)
    if not found:
        return [f"**The case for {name}:** NOT FOUND, fewer than {ENOUGH} recent matches for one of the teams. Research the goals by hand."]
    a, n = found
    m, t = min(len(mine), LAST), min(len(theirs), LAST)
    said = {"yes": "Likely", "no": "Unlikely", "unclear": "Unclear", "doubtful": "Doubtful"}
    kind, bet = SHAPES[a["scores"], a["opponent"]]
    danger = {"yes": f"{other} score, and the lead isn't safe" if a["scores"] == "yes" else f"{other} score and {name} can't answer",
              "no": f"{name} can't break {other} down and it ends level", "unclear": "it stays close and ends level"}[a["opponent"]]
    out = [f"**Will {name} score?** {said[a['scores']]}. They scored in {n['scored']} of their last {m}, and {other} conceded in {n['they conceded']} of {t}.",
           f"**Will {other} score?** {said[a['opponent']]}. They scored in {n['they scored']} of their last {t}, and {name} conceded in {n['conceded']} of {m}.",
           f"**So what kind of match:** {kind} Bet that fits before team news: {bet}.",
           f"**Most likely way a {name} win bet loses:** {danger}. When a strong favourite fails, it is a draw about two times in three."]
    out += [f"**Is the form real?** {x}" for x in [company(mine, rating or {}, other_id, name)] if x]
    out += [f"**With a lead, and behind:** {x}" for x in [leads(list(orders), name)] if x]
    if missing is not None:
        out.append(f"**Does the line-up change it?** {name} start without {missing} of their usual players. {changed_team(missing, cup)[1]}")
    return out
