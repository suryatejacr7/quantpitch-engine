import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import live_board
import live_check as lc
import live_model as lm
import live_train as lt

MODEL = lm.load()
EVEN = [0.40, 0.27, 0.33, 2.5, 0.52]


def match(score=(0, 0), minute=60, red=(0, 0), shots=(8, 8), lg="E0"):
    side = lambda n, i: {"name": n, "full_name": n, "g": score[i], "sot": shots[i] // 3, "sh": shots[i], "crn": 3, "red": red[i], "p": 9}
    return {"id": "7", "lg": lg, "min": minute, "clk": f"{minute}'", "H": side("Lions", 0), "A": side("Bears", 1)}


@pytest.fixture
def live(monkeypatch, tmp_path):
    """One live match, a log in a temporary folder and a price before kickoff. No network."""
    state = {"m": match(), "ft": None}
    monkeypatch.setattr(lc, "LOG", tmp_path / "live_checks.csv")
    monkeypatch.setattr(live_board, "fetch_league", lambda item: [state["m"]])
    monkeypatch.setattr(lc, "price_before", lambda m, typed=None: (EVEN, "ESPN"))
    monkeypatch.setattr(lc, "fetch_final_score", lambda item: (item[0], state["ft"]))
    return state


def chance(bet, m=None, pre=EVEN):
    w, l = lc.chances(m or match(), pre, MODEL)[bet]
    return w / (w + l)


def test_rates_reproduce_the_prices():
    h, a = lm.rates([0.40, 0.70], [0.33, 0.12], [0.52, 0.65], [2.5, 2.5])
    m, gh, ga = lm.table(h, a, np.zeros(2), np.zeros(2))
    assert np.allclose((m * (gh > ga)).sum((1, 2)), [0.40, 0.70], atol=0.02)
    assert np.allclose((m * (gh + ga > 2.5)).sum((1, 2)), [0.52, 0.65], atol=0.02)
    assert len(lm.rates(0.4, 0.33)[0]) == 1        # works without a goals price


def test_outcomes_including_refunds_and_quarter_lines():
    got = lambda bet, h, a: float(lc.outcome(bet, h, a))
    assert (got("home", 1, 1), got("home-dnb", 1, 1), got("home-dc", 1, 1), got("btts", 1, 1)) == (-1, 0, 1, 1)
    assert (got("away-dnb", 0, 1), got("away-dc", 1, 0), got("no-draw", 0, 0), got("btts-no", 2, 0)) == (1, -1, -1, 1)
    assert [got("over-2.75", g, 0) for g in (2, 3, 4)] == [-1, 0.5, 1]
    assert [got("over-2.25", g, 0) for g in (2, 3)] == [-0.5, 1]
    assert [got("over-3", g, 0) for g in (2, 3, 4)] == [-1, 0, 1] and got("under-2.5", 1, 1) == 1
    assert [got("away-ah+1", h, a) for h, a in ((1, 1), (2, 1), (3, 1))] == [1, 0, -1]
    assert [got("home-ah-1", h, 0) for h in (0, 1, 2)] == [-1, 0, 1]
    assert [got("home-ah-0.75", h, 0) for h in (0, 1, 2)] == [-1, 0.5, 1]
    assert lc.bet_name("away-ah+1", "Adelaide", "Mariners") == "Mariners +1 Asian handicap"
    for bad in ("over-2.6", "corner", "over-", "away-ah1", "home-ah-0.6"):
        with pytest.raises(ValueError):
            lc.outcome(bad, 1, 1)


def test_chances_move_the_right_way():
    assert chance("btts", match((1, 0))) > chance("btts") > chance("btts", match(minute=80))
    assert chance("home", match((1, 0))) > chance("home") > chance("home", match((0, 1)))
    assert chance("home", match(red=(0, 1))) > chance("home") > chance("home", match(red=(1, 0)))
    assert chance("home-dc") > chance("home-dnb") > chance("home")
    assert chance("over-0.5", match(shots=(18, 16))) > chance("over-0.5")
    assert chance("btts", match((1, 1))) == pytest.approx(1)


def test_lowest_price_covers_the_margin():
    assert lc.lowest(0.70) == 1.50 and lc.lowest(0.70, tested=False) == 1.58
    assert lc.lowest(0.10) == 14.29 and lc.lowest(0.02) is None


def test_verdict_follows_the_price():
    c = chance("home-dnb")
    ask = lambda price, m=None, pre=EVEN: lc.judge(m or match(), "home-dnb", price, pre, MODEL)
    need = ask(1.5)["lowest"]
    assert ask(need)["system"] == "BET" and ask(round(need - 0.01, 2))["system"] == "FAIR"
    assert ask(round(0.93 / c, 2))["system"] == "SKIP" and "per ₹100" in ask(round(0.93 / c, 2))["reason"]
    assert ask(4.0)["system"] == "SKIP" and "too good" in ask(4.0)["reason"]
    assert ask(need, match(lg="ASC"))["system"] != "BET"          # a league the test did not cover


def test_no_answer_where_the_data_is_thin():
    for m in (match(minute=3), match(minute=88), match((5, 0)), match(red=(2, 0))):
        assert lc.judge(m, "home", 2.0, EVEN, MODEL)["system"] == "NO ANSWER"
    assert lc.judge(match(), "home", 2.0, None, MODEL)["need_pre"]
    assert lc.judge(match((1, 1)), "btts", 1.01, EVEN, MODEL)["system"] == "NO ANSWER"
    assert "no shots" in lc.judge(match(shots=(0, 0)), "home", 2.0, EVEN, MODEL)["warnings"][0]


def test_check_is_saved_settled_and_compared(live):
    lc.check("7", "E0", "btts", "2.05", "BET", "both attacking")
    r = lc.check("7", "E0", "home-dnb", 1.10, "PASS")
    assert r["system"] == "SKIP" and lc.read_log()[0]["pre_h"] == "0.4"
    lc.check("7", "E0", "home-dnb", 1.10, "BET")                    # made after seeing our answer, so it doesn't count
    lc.save_stake(lc.read_log()[0]["id"], "100")
    assert all(not x["result"] for x in lc.settle())
    live["ft"] = (1, 1)
    c = lc.compare(lc.settle())
    assert (c["you"]["calls"], c["you"]["won"], round(c["you"]["profit"], 2)) == (1, 1, 1.05)
    assert c["neither"]["calls"] == 1 and c["neither"]["decided"] == 0      # Draw No Bet refunded
    assert round(c["placed"]["profit"]) == 105
    assert "Won 1 of 1" in lc.record_lines(c)[0] and "needs 50" in lc.record_lines(c)[-1]


def test_bad_input_is_refused_and_not_saved(live):
    for args in (("7", "E0", "btts", "0.9", "BET"), ("7", "E0", "btts", "2", None), ("8", "E0", "btts", "2", "BET"),
                 ("7", "XX", "btts", "2", "BET"), ("7", "E0", "corner", "2", "BET"), ("7", "E0", "btts", "abc", "BET"),
                 ("7", "E0", "over-9.5", "2", "BET")):
        with pytest.raises(ValueError):
            lc.check(*args)
    assert not lc.read_log()


def test_gut_score_needs_enough_bets_and_more_than_luck():
    row = lambda i, won: {"match_id": str(i), "bet": "home", "system": "SKIP", "me": "BET", "price": "2", "chance": "0.5",
                          "result": "1" if won else "-1", "stake": ""}
    say = lambda wins: lc.record_lines(lc.compare([row(i, i < wins) for i in range(100)]))[-1]
    assert "deserves weight" in say(65) and "within luck" in say(55) and "follow the numbers" in say(35)


def test_typed_price_and_nightly_list(monkeypatch, tmp_path):
    assert lc.price_before(match(), [2.4, 3.3, 3.1])[1] == "you"
    monkeypatch.setenv("PAPERBOOK_DIR", str(tmp_path))
    kick = lambda h: (datetime.now(timezone.utc) - timedelta(hours=h)).isoformat()
    head = "kickoff_utc,league,home,away,p_h,p_d,p_a,p_o25,flags\n"
    (tmp_path / "slate.csv").write_text(head + f"{kick(1)},E0,Lions,Bears,0.5,0.3,0.2,0.6,\n")
    assert lc.price_before(match())[0] == [0.5, 0.3, 0.2, 2.5, 0.6]
    (tmp_path / "slate.csv").write_text(head + f"{kick(30)},E0,Lions,Bears,0.5,0.3,0.2,0.6,\n")
    assert lc.slate_price(match()) is None


def test_price_before_kickoff_ignores_live_odds():
    p = lt.before_kickoff([["ESPN BET - Live Odds", -2000, 900, 5000, 2.5, 100, -130], ["DraftKings", 100, 240, 260, 2.5, -110, -110]])
    assert 0.45 < p[0] < 0.50 and abs(sum(p[:3]) - 1) < 1e-9 and p[3:] == [2.5, 0.5]
    assert lt.before_kickoff([["Bet 365", None, None, None, None, None, None]]) is None


def test_page_answers_and_errors(live):
    assert lc.answer("/matches", {})["matches"][0]["bets"][0] == ["home", "Lions to win"]
    r = lc.answer("/check", {"match": "7", "league": "E0", "bet": "btts", "price": "1.85", "me": "PASS", "pre": []})
    assert json.dumps(r) and r["match"] == "Lions 0-0 Bears" and any(x["bet"] == "home" for x in r["others"])
    with pytest.raises(ValueError):
        lc.answer("/check", {"match": "7", "league": "E0", "bet": "btts", "price": "1.85", "me": "BET", "pre": ["2", "", ""]})
    assert lc.answer("/nothing", {}) is None


def test_match_replay_counts_goals_cards_and_shots():
    m = {"tid": {"home": "1", "away": "2"}, "names": {"home": "Lions", "away": "Bears"}, "ft": {"home": 1, "away": 1},
         "stats": {k: {"shotsOnTarget": "1", "totalShots": "2"} for k in ("home", "away")},
         "details": [["10'", "Goal", "1", False, False, True, False], ["45'+2'", "Own Goal", "1", True, False, True, False],
                     ["70'", "Red Card", "2", False, True, False, False]],
         "events": [["10'", "goal", "Lions"], ["20'", "shot-blocked", "Lions"], ["30'", "shot-on-target", "Bears"], ["31'", "shot-off-target", "Bears"]]}
    goals, reds = lt.goals_and_reds(m)
    s = lt.states(goals, reds, lt.shots(m))
    at = lambda minute: s[list(lt.MINUTES).index(minute)].tolist()
    assert at(5) == [[0] * 5, [0] * 5]
    assert at(45) == [[1, 0, 2, 1, 0], [1, 0, 2, 1, 0]] and at(70)[1][1] == 1


HAND = {"home": "Uthai Thani", "away": "Buriram", "minute": "60", "score_h": "0", "score_a": "1", "red_h": "", "red_a": "0"}


def test_typed_match_is_checked_with_the_bigger_margin(live, monkeypatch):
    monkeypatch.setattr(live_board, "fetch_league", lambda item: pytest.fail("a typed match must not ask the feed"))
    r = lc.answer("/check", {"manual": HAND, "bet": "away-dnb", "price": "1.30", "me": "BET", "pre": []})
    assert r["typed"] and r["match"] == "Uthai Thani 0-1 Buriram" and r["lowest"] == lc.lowest(r["chance"], tested=False)
    assert "no shots" in r["warnings"][0] and "10% more" in r["warnings"][1]
    assert lc.read_log()[0]["league"] == "OTHER"
    assert lc.typed_match({**HAND, "minute": "ht"})["min"] == 45
    for bad in ({"minute": ""}, {"minute": "6x"}, {"home": " "}, {"away": "uthai thani"}, {"score_a": "-1"}, {"red_h": "9"}):
        with pytest.raises(ValueError):
            lc.typed_match({**HAND, **bad})
    with pytest.raises(ValueError):         # prices that can't belong to one match
        lc.answer("/check", {"manual": HAND, "bet": "away", "price": "1.3", "me": "BET", "pre": ["1.2", "1.3", "1.5"]})


def test_typed_match_waits_for_a_typed_final_score(live):
    live["ft"] = (0, 0)
    for minute in ("50", "60"):
        lc.check(None, None, "away-dnb", 1.3, "BET", manual={**HAND, "minute": minute})
    lc.check("7", "E0", "home", 2, "PASS")
    rows = lc.settle()
    assert [r["result"] for r in rows] == ["", "", "-1"]        # the feed settles only its own match
    waiting = lc.unfinished(rows)
    assert [w["away"] for w in waiting] == ["Buriram"]
    lc.save_final(waiting[0]["id"], "1", "1")
    assert lc.read_log()[0]["result"] == "0"
    lc.save_final(waiting[0]["id"], "1", "2")                   # typing it again corrects it
    assert lc.read_log()[1]["ft"] == "1-2" and not lc.unfinished(lc.read_log())
    assert lc.compare(lc.read_log())["you"]["won"] == 1
    for bad in ((waiting[0]["id"], "", "1"), ("7", "1", "1"), (waiting[0]["id"], "1", "x")):
        with pytest.raises(ValueError):
            lc.save_final(*bad)


@pytest.fixture
def price_list(monkeypatch, tmp_path):
    """A nightly price list, a folder for saved matches and one match in the feed."""
    monkeypatch.setenv("PAPERBOOK_DIR", str(tmp_path))
    monkeypatch.setattr(lc, "KEPT", tmp_path / "live_typed.json")
    monkeypatch.setattr(lc, "live_matches", lambda: [match()])
    kick = lambda h: (datetime.now(timezone.utc) - timedelta(hours=h)).isoformat()
    (tmp_path / "slate.csv").write_text("kickoff_utc,league,home,away,p_h,p_d,p_a,p_o25,flags\n"
        f"{kick(1)},E0,Lions,Bears,0.5,0.3,0.2,0.6,\n{kick(1)},THA,Uthai Thani FC,Buriram United,0.16,0.2,0.64,0.6,\n"
        f"{kick(-1)},THA,Pattani FC,Chonburi FC,0.3,0.3,0.4,0.5,\n{kick(-2)},E0,Tigers,Wolves,0.3,0.3,0.4,0.5,\n"
        f"{kick(-20)},THA,Later,Match,0.3,0.3,0.4,0.5,\n{kick(2)},TKC,Sivasspor,Samsunspor,0.01,0.02,0.97,,\n")
    return tmp_path


def test_matches_without_live_scores_come_from_the_price_list(price_list):
    listed = lc.answer("/matches", {})["listed"]        # not the feed's own match, one it will bring at kickoff, or tomorrow's
    assert [x["home"] for x in listed] == ["Sivasspor", "Uthai Thani FC", "Pattani FC"] and listed[1]["pre"] == ["6.25", "5.00", "1.56"]
    m = lc.typed_match({**HAND, **{k: listed[1][k] for k in ("home", "away", "league")}})
    assert lc.price_before(m) == ([0.16, 0.2, 0.64, 2.5, 0.6], "Pinnacle")
    assert lc.price_before(lc.typed_match(HAND)) == (None, "")
    odd = lc.typed_match({**HAND, **{k: listed[0][k] for k in ("home", "away", "league")}})
    assert "team news" in lc.judge(odd, "away", 1.5, lc.price_before(odd)[0], MODEL)["warnings"][-1]


def test_missing_price_list_is_downloaded_or_explained(price_list, monkeypatch):
    path = price_list / "slate.csv"
    body = path.read_bytes()
    monkeypatch.setattr(lc.sync, "_ledger", lambda *a: pytest.fail("a new copy must not be downloaded again"))
    assert lc.refresh_list() == ""
    path.unlink()
    monkeypatch.setattr(lc.sync, "_ledger", lambda *a: body)
    assert lc.refresh_list() == "" and path.read_bytes() == body
    def fails(*a):
        raise SystemExit("GITHUB_PAT is missing")
    monkeypatch.setattr(lc.sync, "_ledger", fails)
    lc.os.utime(path, (0, 0))
    assert lc.refresh_list() == "" and path.exists()        # an old copy is better than none
    path.unlink()
    assert "GITHUB_PAT is missing" in lc.answer("/matches", {})["problem"]


def test_own_match_and_taps_survive_a_restart(price_list):
    at = f"{datetime.now(live_board.IST) + timedelta(hours=1):%H:%M}"
    key = lc.answer("/add", {"home": "Al Najma", "away": "Al Saqer", "at": at, "pre": ["4,5", "3.6", "1.75"]})["key"]
    state = {"kick": 1, "second": 0, "score_h": 1, "score_a": 0, "red_h": 0, "red_a": 0}
    lc.answer("/keep", {"key": key, "state": state})
    tha = lc.hand_list([])[1]
    lc.answer("/keep", {"key": tha["key"], "state": state})
    found = {x["home"]: x for x in lc.hand_list([])}
    assert found["Al Najma"]["own"] and found["Al Najma"]["state"] == state and found["Al Najma"]["label"].startswith(at)
    assert found["Al Najma"]["pre"] == ["4.5", "3.6", "1.75"] and tha["state"] is None and lc.kept()[tha["key"]]["state"] == state
    lc.answer("/forget", {"key": key})
    assert "Al Najma" not in {x["home"] for x in lc.hand_list([])}
    for bad in ({"at": "25:00"}, {"at": ""}, {"pre": []}, {"pre": ["1.2", "1.3", "1.4"]}, {"pre": ["a", "2", "3"]}, {"home": ""}):
        with pytest.raises(ValueError):
            lc.answer("/add", {"home": "A", "away": "B", "at": at, "pre": ["2", "3.4", "3.9"], **bad})


def test_board_star_picks_the_bet():
    assert lc.star(match(shots=(3, 3)), []) == (None, "")
    pressed = lambda m, h, a: (m["H"].update(p=h), m["A"].update(p=a), lc.star(m, [])[0])[-1]
    assert pressed(match((0, 1), 50, shots=(18, 3)), 40, 6) == "home-dc"
    assert pressed(match((0, 0), 50, shots=(12, 12)), 20, 20) == "btts"
    assert pressed(match((0, 0), 65, shots=(12, 12)), 20, 20) == "over-0.5"


def test_typed_win_prices_still_get_a_sensible_goal_count():
    assert 0.5 < lm.usual_over(0.40, 0.27, 0.33) < 0.6 and lm.usual_over(0.80, 0.13, 0.07) > 0.6
    assert abs(chance("btts", pre=[0.40, 0.27, 0.33, None, None]) - chance("btts")) < 0.03


def test_bets_follow_the_typed_score():
    names = dict(lc.answer("/bets", {**HAND, "home": ""})["bets"])
    assert names["home"] == "Home to win" and "over-1.5" in names and "over-0.5" not in names
