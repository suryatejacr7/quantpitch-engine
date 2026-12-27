from datetime import datetime, timedelta, timezone

import checklist as ck

AT = datetime(2026, 12, 27, 15, tzinfo=timezone.utc)


def game(h, a, hg, ag, days):
    return {"at": AT - timedelta(days=days), "h": h, "a": a, "hg": hg, "ag": ag, "home": h, "away": a}


def row(t, rank, pts, zone="", played=10):
    return {"id": t, "name": t, "group": 0, "rank": rank, "pts": pts, "played": played, "zone": zone}


def test_goals_count_from_the_teams_own_side():
    rows = [game("A", "B", 0, 3, 3), game("B", "A", 2, 1, 2)]
    assert ck.wdl(rows, "B") == (2, 0, 0) and ck.wdl(rows, "A") == (0, 0, 2)
    assert ck.goals(rows, "B") == "2W 0D 0L, goals 5-1, scored in 2 of 2, conceded in 1, both scored in 1"


def test_a_long_break_starts_a_new_season():
    rows = [game("A", "B", 1, 0, 200), game("A", "C", 1, 0, 20), game("D", "A", 0, 1, 10)]
    assert ck.season_of(rows) == rows[1:]
    f = ck.facts("A", "B", True, {"A": rows})
    assert f["venue"] == rows[1:2] and f["met"] == rows[:1]
    assert ck.season_of([]) == []


def test_ticks_need_enough_matches():
    strong = {"season": [], "form": [game("A", "X", 2, 0, d) for d in range(6)], "venue": [game("A", "X", 2, 0, d) for d in range(6)],
              "met": [game("A", "B", 1, 0, d) for d in range(3)]}
    weak = {"season": [], "form": [game("B", "X", 0, 2, d) for d in range(6)], "venue": [game("X", "B", 2, 0, d) for d in range(5)], "met": strong["met"]}
    t = ck.ticks(strong, weak, "A", "B", 0.6, True)
    assert all(t.values()) and ck.count(t) == "6 of 6"
    back = ck.ticks(weak, strong, "B", "A", 0.2, None)
    assert ck.count(back) == "0 of 5"
    empty = {"season": [], "form": [], "venue": [], "met": []}
    assert set(ck.ticks(empty, empty, "A", "B", None, None).values()) == {None}
    assert ck.careful(t, back) == "" and ck.careful(back, t) == "form, meetings, ground and opponent don't back the favourite"
    assert ck.careful({**back, "form": True}, t) == "the opponent has points of its own"


def test_need_names_rivals_and_their_matches():
    table = {r["id"]: r for r in (row("A", 1, 20, "Promotion"), row("B", 2, 18), row("C", 3, 10), row("D", 4, 5))}
    tick, text = ck.climb(table, "B", {"A": "D at home"})
    assert tick and "pass or join A 20 (plays D at home)" in text and "a line is close: Promotion" in text
    assert ck.climb(table, "D", {}) == (False, "4 of 4, 5 points in 10; nobody within 3 points either way")
    assert ck.climb(table, "Z", {})[0] is None


def test_an_old_table_is_not_used():
    games = [game("A", "B", 1, 0, 7 * k) for k in range(1, 11)][::-1]
    assert ck.usable({t: row(t, 1, 1, played=10) for t in "AB"}, games)
    assert not ck.usable({t: row(t, 1, 1, played=30) for t in "AB"}, games)
    assert not ck.usable({}, games)


def test_bet_types():
    assert ck.fits(("A", "B"), [0.65, 0.2, 0.15], 0.5) == [(0.65, "A to win")]
    c, text = ck.fits(("A", "B"), [0.2, 0.25, 0.55], 0.62)[0]
    assert text == "B Draw No Bet" and abs(c - 0.55 / 0.75) < 1e-9
    assert ck.fits(("A", "B"), [0.2, 0.25, 0.55], 0.62)[1] == (0.62, "both teams to score")
    assert ck.fits(("A", "B"), [0.38, 0.27, 0.35], 0.5) == [] == ck.fits(("A", "B"), None, 0.5)
    assert abs(ck.btts_chance(0.5, [game("A", "B", 1, 1, 1)] * 10, []) - 0.56) < 1e-9


def test_uae_matches_and_a_table_from_results(monkeypatch):
    def match(day, h, a, score=None, league="2572"):
        m = {"time": f"2026-12-{day} 4:50 PM", "club1": h, "club2": a, "competition_id": league}
        return {**m, "status_id": "5", "team1_score": str(score[0]), "team2_score": str(score[1])} if score else m
    rows = [match(20, "A", "B", (2, 0)), match(13, "B", "C", (1, 1)), match(27, "C", "A"), match(29, "A", "C"), match(20, "X", "Y")]
    monkeypatch.setattr(ck.Emirates, "matches", lambda self, start, end: rows)
    done, today = ck.read_uae(AT - timedelta(hours=6), AT + timedelta(hours=18))["UAE2"]
    assert [g["home"] for g in done] == ["B", "A"] and [g["home"] for g in today] == ["C"]
    table = ck.table_from(done)
    assert [(t, table[t]["pts"], table[t]["rank"]) for t in ("A", "C", "B")] == [("A", 3, 1), ("C", 1, 2), ("B", 1, 3)]
