from datetime import datetime, timedelta, timezone

import match_sheet as ms

AT = datetime(2026, 12, 23, 18, tzinfo=timezone.utc)


def game(gf, ga, days, home=True, opp="Other", slug="gre.1"):
    return {"id": "1", "at": AT - timedelta(days=days), "slug": slug, "home": home, "neutral": False, "opp_id": "9", "opp": opp,
            "gf": gf, "ga": ga, "season": "2026-27", "done": gf is not None, "city": "", "venue": ""}


def test_records_and_habits():
    games = [game(2, 1, 3), game(0, 0, 7), game(1, 3, 10)]
    assert ms.record(games) == "1W 1D 1L in 3, scores 1.0 and concedes 1.3 a game"
    assert ms.goal_habits(games) == "last 3: both scored 2, over 2.5 2, clean sheets 1, failed to score 1"
    assert ms.form(games).startswith("W 2-1 v Other (20 Dec); D 0-0")
    assert ms.record([]) == ms.goal_habits([]) == ms.form([]) == ms.MISSING


def test_rest_counts_from_kickoff_and_skips_later_matches():
    text = ms.rest([game(1, 0, -5), game(2, 1, 3), game(0, 0, 20)], [game(None, None, 0), game(None, None, -4, opp="Milan")], AT)
    assert text == "3 days since Other (home); 1 in the last 14 days; next Milan in 4 days (gre.1)"
    assert ms.rest([], [], AT) == ms.MISSING


def test_shared_names():
    t = lambda i, n: {"id": i, "displayName": n, "shortDisplayName": n, "name": n, "location": n}
    lists = {"KSA": [t("1", "Al Ahli"), t("2", "Al Nassr")], "EGY": [t("3", "Al Ahli"), t("4", "Zamalek")]}
    assert ms.pair("Al Ahli", "Al Nassr", lists) == ("1", "2", "Al Ahli", "Al Nassr")
    assert ms.pair("al ahli", "Zam", lists)[:2] == ("3", "4")
    try:
        ms.pair("Nobody", "Zamalek", lists)
        assert False
    except SystemExit as err:
        assert "no such team" in str(err)


def test_key_players_flags_who_is_missing():
    usual = ms.regulars([{"1": "Keeper", "2": "Striker"}] * 4 + [{"1": "Keeper", "3": "Kid"}] * 2)
    assert usual == {"1": ("Keeper", 6), "2": ("Striker", 4)}
    top = {"goals": [("2", "Striker", "9")], "assists": [("4", "Maker", "5")]}
    text = "\n".join(ms.key_players({"1": "Keeper", "3": "Kid"}, {"2": "Striker"}, usual, top, 6))
    assert "Striker (4 of last 6 starts, on the bench)" in text and "Maker (5 assists), not in the squad" in text
    before = "\n".join(ms.key_players({}, {}, usual, top, 6))
    assert "not out yet; look for: Keeper, Striker" in before
    assert "regular starters NOT FOUND" in "\n".join(ms.key_players({}, {}, {}, {}, 0))


def test_chances_need_real_stats():
    a, b = {"totalShots": 10.0, "shotsOnTarget": 4.0}, {"totalShots": 6.0, "shotsOnTarget": 1.0}
    assert "shots 10.0 for, 6.0 against" in ms.chances([(a, b), (a, b)])
    zero = {"totalShots": 0.0, "shotsOnTarget": 0.0}
    assert ms.chances([]) == ms.chances([(zero, zero)]) == ms.MISSING


def test_price_move():
    side = lambda o, c: {"open": {"odds": o}, "close": {"odds": c}}
    s = {"pickcenter": [{"provider": {"name": "Book"}, "moneyline": {"home": side("+100", "-125"), "draw": side("+240", "EVEN"), "away": {}}}]}
    assert ms.price_move(s, ("A", "B")) == "Book, opening to now: A 2.00 to 1.80, Draw 3.40 to 2.00"
    assert ms.price_move({}, ("A", "B")) == ms.MISSING


def test_a_dead_feed_gives_none(monkeypatch):
    def down(*a, **k):
        raise ms.requests.ConnectionError
    monkeypatch.setattr(ms.requests, "get", down)
    assert ms.many(lambda c: ms.get(c), ["x"]) == [None]
    assert ms.schedule("1") == ([], [])


def test_scorelines_and_season_halves():
    games = [game(3, 1, 3), game(2, 0, 7), game(4, 0, 10), game(0, 0, 14), game(1, 1, 20), game(0, 1, 27)]
    assert ms.scorelines(games, 3) == "3-1, 2-0, 4-0; both scored 1 of 3, over 2.5 2"
    assert ms.over_season(games) == "first 1 scored and 2 conceded in 3; latest 9 scored and 1 conceded in 3"
    assert ms.MISSING in ms.over_season(games[:5]) and ms.scorelines([]) == ms.MISSING


def test_meetings_at_this_ground():
    everywhere, here = ms.meetings([game(2, 0, 60), game(1, 1, 200) | {"home": False}, game(0, 1, 400)], ("A", "B"))
    assert "1 A wins, 1 draws, 1 B wins. 2-0, 1-1, 0-1; both scored 1 of 3" in everywhere
    assert "1 A wins, 0 draws, 1 B wins. 2-0, 0-1; both scored 0 of 2" in here
    assert ms.MISSING in ms.meetings([], ("A", "B"))[0]
