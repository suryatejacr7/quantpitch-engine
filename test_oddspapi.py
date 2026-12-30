import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import core
import oddspapi
import paper

NOW = datetime.now(timezone.utc)
SOON = (NOW + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _market(ids, prices, active=True):
    return {"marketActive": active, "outcomes": {
        i: {"players": {"0": {"active": True, "price": p}}} for i, p in zip(ids, prices)}}


def _odds(fid, book, x12, ou=None, suspended=False):
    markets = {"101": _market(("101", "102", "103"), x12)}
    if ou:
        markets["1010"] = _market(("1010", "1011"), ou)
    return {"fixtureId": fid, "bookmakerOdds": {book: {
        "bookmakerIsActive": True, "suspended": suspended, "markets": markets}}}


def _fixture(fid, tid, home, away):
    return {"fixtureId": fid, "tournamentId": tid, "startTime": SOON,
            "participant1Name": home, "participant2Name": away}


@pytest.fixture
def api(monkeypatch):
    """Fake OddsPapi: set .fixtures, .odds[(tournament, book)] and .left, then read .calls."""
    class Api:
        fixtures, odds, left, calls = [], {}, 200, []
    fake = Api()
    fake.calls = []

    def get(path, **params):
        if path != "account":
            fake.calls.append((path, params))
        if path == "account":
            return {"current_subscription_id": "s", "subscriptions": [
                {"subscription_id": "s", "request_limit": 250, "request_count": 250 - fake.left}]}
        if path == "fixtures":
            return fake.fixtures
        if path == "odds-by-tournaments":
            return [o for t in params["tournamentIds"].split(",")
                    for o in fake.odds.get((int(t), params["bookmaker"]), [])]
        if path == "scores":
            return fake.scores
    monkeypatch.setenv("ODDS_API_KEY_2", "k")
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    monkeypatch.setattr(oddspapi, "get", get)
    return fake


def test_board_reads_like_the_odds_api(api):
    api.fixtures = [_fixture("id1", 1015, "Persija", "Persib"), _fixture("id9", 999999, "X", "Y")]
    api.odds = {(1015, "pinnacle"): [_odds("id1", "pinnacle", (2.0, 3.5, 4.0), (1.9, 1.95))],
                (1015, "dafabet"): [_odds("id1", "dafabet", (2.3, 3.3, 3.6), (1.85, 1.9))]}
    found, missing = oddspapi.board(["IDN", "E0"], NOW, 24)
    assert list(found) == ["IDN"] and missing == []
    m = paper.parse_event(found["IDN"][0])
    assert m["1x2"]["best"] == [2.3, 3.3, 3.6] and m["1x2"]["book"] == ["dafabet"] * 3
    assert np.allclose(m["1x2"]["ref"], core.devig([2.0, 3.5, 4.0]))
    assert m["ou25"]["best"] == [1.85, 1.9]
    assert len(api.calls) == 3      # fixtures, then one per book


def test_other_bet_types_come_from_the_same_requests(api):
    api.fixtures = [_fixture("id1", 1015, "Persija", "Persib")]
    api.odds = {(1015, b): [_odds("id1", b, (2.0, 3.5, 4.0), (1.9, 1.95))] for b in oddspapi.BOOKS}
    api.odds[(1015, "dafabet")][0]["bookmakerOdds"]["dafabet"]["markets"] |= {
        "10214": _market(("10214", "10215"), (1.45, 2.6)), "101902": _market(("101902", "101903", "101904"), (1.25, 1.3, 1.8)),
        "104": _market(("104", "105"), (1.7, 2.1)), "10174": _market(("10174", "10175"), (2.3, 1.6))}
    more = paper.parse_more(oddspapi.board(["IDN"], NOW, 24)[0]["IDN"][0])
    assert more["book"] == {"dnb": [1.45, 2.6], "dc": [1.25, 1.3, 1.8], "btts": [1.7, 2.1],
                            "ou": {"2.5": [1.9, 1.95], "3": [2.3, 1.6]}}
    assert list(more["fair"]["ou"]) == ["2.5"] and len(api.calls) == 3


def test_leagues_are_batched_by_five(api):
    codes = ["E0", "D1", "SP1", "I1", "F1", "E1"]
    api.fixtures = [_fixture(f"id{i}", core.ODDSPAPI[c], "A", "B") for i, c in enumerate(codes)]
    _, missing = oddspapi.board(codes, NOW, 24)
    assert len(api.calls) == 1 + 2 * 2
    assert sorted(missing) == sorted(codes)     # playing but unpriced: try the other source


def test_stops_before_the_monthly_limit(api):
    api.fixtures = [_fixture("id1", 17, "A", "B")]
    api.left = 2
    assert oddspapi.board(["E0", "D1"], NOW, 24) == ({}, ["E0"])
    api.left = 0
    assert oddspapi.board(["E0", "D1"], NOW, 24) == ({}, ["E0", "D1"])
    assert [c[0] for c in api.calls] == ["fixtures"]


def test_says_so_when_dafabet_has_no_prices_at_all(api, capsys):
    api.fixtures = [_fixture("id1", 17, "Arsenal", "Leeds")]
    api.odds = {(17, "pinnacle"): [_odds("id1", "pinnacle", (1.5, 4.5, 7.0))]}
    found, _ = oddspapi.board(["E0"], paper.now(), 30)
    assert found["E0"] and "Dafabet: OddsPapi sent 0 matches but no usable price" in capsys.readouterr().out


def test_a_stopped_dafabet_feed_gives_its_last_prices_with_their_time(api, capsys):
    api.fixtures = [_fixture("id1", 1015, "Persija", "Persib")]
    def dafabet(hours):
        quote = _odds("id1", "dafabet", (2.3, 3.3, 3.6))
        quote["bookmakerOdds"]["dafabet"]["bookmakerIsActive"] = False
        for m in quote["bookmakerOdds"]["dafabet"]["markets"].values():
            for o in m["outcomes"].values():
                o["players"]["0"]["changedAt"] = (NOW - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        api.odds = {(1015, "pinnacle"): [_odds("id1", "pinnacle", (2.0, 3.5, 4.0))], (1015, "dafabet"): [quote]}
        return oddspapi.board(["IDN"], NOW, 24)[0]["IDN"][0]
    e = dafabet(8)
    assert paper.parse_event(e)["1x2"]["best"] == [2.3, 3.3, 3.6] and e["old"].startswith(f"{NOW - timedelta(hours=8):%Y-%m-%dT%H:%M}")
    assert "feed stopped. Using its last prices" in capsys.readouterr().out
    e = dafabet(30)         # too old to say anything
    assert paper.parse_event(e)["1x2"]["best"] == [0, 0, 0] and "old" not in e and "no usable price" in capsys.readouterr().out


def test_suspended_prices_are_ignored(api):
    api.fixtures = [_fixture("id1", 17, "A", "B")]
    api.odds = {(17, "pinnacle"): [_odds("id1", "pinnacle", (2.0, 3.5, 4.0))],
                (17, "dafabet"): [_odds("id1", "dafabet", (9.0, 9.0, 9.0), suspended=True)]}
    found, _ = oddspapi.board(["E0"], NOW, 24)
    m = paper.parse_event(found["E0"][0])["1x2"]
    assert m["best"] == [0.0] * 3 and m["ref"] is not None


def _run_signals(tmp_path, monkeypatch, leagues="IDN"):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    paper.signals(argparse.Namespace(leagues=leagues, extra=False, hours=24, source="auto", file=None))
    return paper.read_ledger()


def test_signal_logged_once_at_dafabet(api, tmp_path, monkeypatch):
    api.fixtures = [_fixture("id1", 1015, "Persija", "Persib")]
    api.odds = {(1015, "pinnacle"): [_odds("id1", "pinnacle", (2.0, 3.5, 4.0))],
                (1015, "dafabet"): [_odds("id1", "dafabet", (2.3, 3.3, 3.6))]}
    rows = _run_signals(tmp_path, monkeypatch)
    assert [(r["selection"], r["book"], r["odds"]) for r in rows] == [("H", "dafabet", "2.3")]
    rows[0]["event_id"] = "f" * 32          # same match, first priced by The Odds API
    paper.write_ledger(rows)
    assert len(_run_signals(tmp_path, monkeypatch)) == 1


def test_odds_api_covers_what_oddspapi_misses(api, tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "k1")
    monkeypatch.setattr(paper, "has_fixture", lambda c, h: True)
    asked = []
    monkeypatch.setattr(paper, "fetch_odds", lambda sport: asked.append(sport) or [])
    monkeypatch.setattr(oddspapi, "board", lambda codes, at, hours: ({}, codes))
    _run_signals(tmp_path, monkeypatch, "SC0,IDN")
    assert asked == ["soccer_spl"]          # The Odds API has no Indonesia


def test_settles_from_oddspapi_scores_over_90_minutes(api, tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(paper, "espn_scoreboard_scores", lambda *a: [])
    ko = (NOW - timedelta(hours=5)).isoformat()
    paper.write_ledger([{"track": "line", "event_id": "id1", "market": "1x2", "selection": "D", "league": "IDN",
                         "kickoff_utc": ko, "home": "A", "away": "B", "odds": "3.2", "units": "1", "status": "open"}])
    half = lambda h, a: {"participant1Score": h, "participant2Score": a}
    api.scores = {"scores": {"periods": {"p1": half(1, 0), "p2": half(0, 1)}}}
    paper.settle(argparse.Namespace(source="auto", file=None))
    assert paper.read_ledger()[0]["status"] == "open"       # not finished yet
    api.scores["scores"]["periods"]["fulltime"] = half(2, 1)    # includes extra time
    paper.settle(argparse.Namespace(source="auto", file=None))
    row = paper.read_ledger()[0]
    assert row["status"] == "won" and (row["score_h"], row["score_a"]) == ("1", "1")


def test_without_the_second_key_nothing_changes(monkeypatch):
    monkeypatch.delenv("ODDS_API_KEY_2", raising=False)
    assert not oddspapi.enabled()
    assert paper.pick_leagues(argparse.Namespace(leagues=None, extra=False)) == core.PRIORITY


def test_every_league_has_a_tournament_id():
    assert set(core.ODDSPAPI) == set(core.ODDS_LEAGUES)
    assert len(set(core.ODDSPAPI.values())) == len(core.ODDSPAPI)


def test_cup_missing_from_espn_is_not_looked_up_there(monkeypatch):
    monkeypatch.setattr(paper, "espn_events", lambda *a: pytest.fail("ESPN has no such league"))
    assert paper.espn_scoreboard_scores("SSC", NOW, NOW) == []


def test_handicap_lines_come_from_the_same_requests_and_only_from_dafabet(api):
    api.fixtures = [_fixture("id1", 1015, "Persija", "Persib")]
    api.odds = {(1015, b): [_odds("id1", b, (3.5, 3.75, 1.93))] for b in oddspapi.BOOKS}
    for b, plus in (("dafabet", (1.93, 1.92)), ("pinnacle", (1.99, 1.95))):
        api.odds[(1015, b)][0]["bookmakerOdds"][b]["markets"]["1076"] = _market(("1076", "1077"), plus)
    more = paper.parse_more(oddspapi.board(["IDN"], NOW, 24)[0]["IDN"][0])
    assert more["book"] == {"ah": {"0.5": [1.93, 1.92]}} and len(api.calls) == 3
