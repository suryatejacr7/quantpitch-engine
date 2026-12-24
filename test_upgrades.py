import argparse
import csv
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import core
import paper


def test_core_no_fragmentation_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "CACHE", tmp_path)
    monkeypatch.setattr(core, "CORE", {"E0": ("soccer_epl", "eng.1")})
    monkeypatch.setattr(core, "_season_codes", lambda first=2016, today=None: ["2526"])
    # Wide 110-column CSV mimicking football-data.co.uk
    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"] + [f"Extra{i}" for i in range(105)]
    row = ["13/12/2026", "Arsenal", "Chelsea", 2, 1] + [1.5] * 105
    pd.DataFrame([row], columns=cols).to_csv(tmp_path / "E0_2526.csv", index=False)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df = core._from_football_data(refresh=False)
    perf_warnings = [x for x in w if issubclass(x.category, pd.errors.PerformanceWarning)]
    assert len(perf_warnings) == 0
    assert len(df) == 1 and df.loc[0, "league"] == "E0"


def test_shrunk_model_probs_caps_longshot_inflation():
    mp = np.array([0.80, 0.11, 0.09])      # raw model gives longshot 9%
    base = np.array([0.85, 0.10, 0.05])    # market gives longshot 5%
    shrunk = paper.shrunk_model_probs(mp, base, "1x2", {"1x2": 0.8})
    # Capped at MODEL_BLEND_W=0.40, so shrunk longshot prob stays much closer to market
    assert shrunk[2] < 0.07
    assert np.isclose(shrunk.sum(), 1.0)


def test_settle_instant_via_odds_api_and_espn_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    ko = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    paper.write_ledger([
        {"track": "model", "event_id": "ev1", "market": "1x2", "selection": "H", "league": "E0",
         "kickoff_utc": ko, "home": "Arsenal", "away": "Chelsea", "created_utc": ko,
         "odds": "2.10", "book": "bet365", "model_p": "0.52", "market_p": "0.48",
         "ev": "0.05", "units": "1", "status": "open"},
        {"track": "line", "event_id": "ev2", "market": "ou25", "selection": "O", "league": "I1",
         "kickoff_utc": ko, "home": "Inter", "away": "Torino", "created_utc": ko,
         "odds": "1.95", "book": "bet365", "model_p": "", "market_p": "0.53",
         "ev": "0.03", "units": "1", "status": "open"},
    ])
    # football-data.co.uk has not published Sunday's results yet (empty match frame)
    empty_fd = pd.DataFrame(columns=core.COLS)
    empty_fd["date"] = pd.to_datetime(empty_fd["date"])
    monkeypatch.setattr(paper, "load_matches", lambda *a, **kw: empty_fd)

    # Odds API settles ev1 (E0), returns nothing for I1 so ESPN fallback settles ev2
    def fake_odds_get(path, **params):
        if path.startswith("soccer_epl"):
            return [{"id": "ev1", "completed": True, "home_team": "Arsenal", "away_team": "Chelsea",
                     "scores": [{"name": "Arsenal", "score": "2"}, {"name": "Chelsea", "score": "0"}]}]
        return []

    monkeypatch.setattr(paper, "odds_get", fake_odds_get)
    monkeypatch.setattr(paper, "espn_scoreboard_scores", lambda lg, s, e: [
        (paper.iso(ko), {"inter"}, {"torino"}, 3, 1)
    ] if lg == "I1" else [])

    paper.settle(argparse.Namespace(source="auto", file=None))
    settled = paper.read_ledger()
    assert settled[0]["status"] == "won" and settled[0]["score_h"] == "2" and settled[0]["score_a"] == "0"
    assert settled[1]["status"] == "won" and settled[1]["score_h"] == "3" and settled[1]["score_a"] == "1"


def test_today_card_and_unified_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    future_ko = (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat()
    paper.write_ledger([
        {"track": "model", "event_id": "ev3", "market": "1x2", "selection": "H", "league": "E0",
         "kickoff_utc": future_ko, "home": "Liverpool", "away": "Everton", "created_utc": future_ko,
         "odds": "2.00", "book": "bet365", "model_p": "0.56", "market_p": "0.52",
         "ev": "0.08", "units": "1", "status": "open"},
    ])
    with (tmp_path / "board_alerts_settled.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["signal_key", "outcome", "scored_after"])
        w.writeheader()
        w.writerow({"signal_key": "OPEN_BTTS -> BTTS Yes", "outcome": "WIN", "scored_after": "Y"})

    paper.today(argparse.Namespace(bankroll=2000.0))
    out_today = capsys.readouterr().out     # paper rows of the older tracks are not shown as bets
    assert "No upcoming fixtures" in out_today and "₹" not in out_today

    paper.report(argparse.Namespace())
    out_rep = capsys.readouterr().out
    assert "[live-board] settled 1 (1W 0P 0L | 100.0% ex-P)" in out_rep


CLOSE_COLS = ["ch", "cd", "ca", "co", "cu", "ach", "acd", "aca", "aco", "acu"]


def _result(**odds):
    return argparse.Namespace(hg=2, ag=0, **{**dict.fromkeys(CLOSE_COLS, float("nan")), **odds})


def _bet(**kw):
    return {"track": "line", "event_id": "e1", "market": "1x2", "selection": "H", "league": "E0",
            "kickoff_utc": "2026-12-13T15:00:00+00:00", "home": "Arsenal", "away": "Chelsea",
            "odds": "2.2", "units": "1", "status": "open", "clv": "", **kw}


def test_clv_prefers_pinnacle_then_market_average():
    avg = dict(ach=2.1, acd=3.4, aca=3.6)
    r = _bet()
    paper.settle_row(r, _result(ch=2.0, cd=3.5, ca=4.0, **avg))
    assert r["close_utc"] == "football-data closing"
    r = _bet()
    paper.settle_row(r, _result(**avg))
    assert r["close_utc"] == "football-data avg closing"
    assert np.isclose(r["clv"], 2.2 * core.devig([2.1, 3.4, 3.6])[0] - 1, atol=1e-3)
    r = _bet()
    paper.settle_row(r, _result())
    assert r["clv"] == ""


def test_merge_keeps_each_bet_once_and_prefers_settled(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "other.csv")
    paper.write_ledger([_bet(status="won", pnl="1.2"), _bet(event_id="e2"), _bet(event_id="e3")])
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    paper.write_ledger([_bet(), _bet(event_id="e2", status="lost", pnl="-1")])
    args = argparse.Namespace(file=str(tmp_path / "other.csv"))
    paper.merge(args)
    paper.merge(args)   # repeating changes nothing
    assert [(r["event_id"], r["status"]) for r in paper.read_ledger()] == [
        ("e1", "won"), ("e2", "lost"), ("e3", "open")]


def test_out_of_credits_stops_paid_calls(monkeypatch):
    calls = []

    class Reply:
        status_code, text, headers = 401, '{"error_code":"OUT_OF_USAGE_CREDITS"}', {}

    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    monkeypatch.setattr(paper, "ODDS_MIN_INTERVAL", 0)
    monkeypatch.setattr(paper, "OUT_OF_CREDITS", False)
    monkeypatch.setattr(paper.requests, "get", lambda url, **kw: calls.append(url) or Reply())
    paper.fetch_odds("soccer_epl")
    paper.fetch_odds("soccer_spain_la_liga")
    assert len(calls) == 1
    paper.odds_get("soccer_epl/events")   # free, so still allowed
    assert len(calls) == 2


def test_settle_uses_free_scores_before_paid_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    ko = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    paper.write_ledger([_bet(league="SC0", home="Rangers", away="Hearts", kickoff_utc=ko)])
    monkeypatch.setattr(paper, "espn_scoreboard_scores",
                        lambda lg, s, e: [(paper.iso(ko), {"rangers"}, {"hearts"}, 2, 0)])
    paid = []
    monkeypatch.setattr(paper, "odds_get", lambda path, **kw: paid.append(path) or [])
    paper.settle(argparse.Namespace(source="auto", file=None))
    assert paper.read_ledger()[0]["status"] == "won" and paid == []


def _signals_ledger(tmp_path, monkeypatch, weight):
    """Run `signals` on one mocked fixture and return the tracks that were logged."""
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(paper, "HERE", tmp_path)
    (tmp_path / "weights.json").write_text(f'{{"1x2": {weight}, "ou": {weight}}}')
    monkeypatch.setenv("ODDS_API_KEY", "test-key")

    class Model:
        idx = {"Arsenal": 0, "Chelsea": 1}
        ready = staticmethod(lambda h, a: True)
        predict = staticmethod(lambda h, a: {"H": .52, "D": .25, "A": .23, "O": .5, "U": .5,
                                             "BTTS": .5, "xg_h": 1.5, "xg_a": 1.1})

    prices = lambda key, h, d, a: {"key": key, "markets": [{"key": "h2h", "outcomes": [
        {"name": "Arsenal", "price": h}, {"name": "Draw", "price": d}, {"name": "Chelsea", "price": a}]}]}
    ko = (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat()
    monkeypatch.setattr(paper, "load_matches", lambda *a, **k: pd.DataFrame({"date": [pd.Timestamp.today()]}))
    monkeypatch.setattr(paper, "fit_models", lambda d, codes: {"E0": Model})
    monkeypatch.setattr(paper, "has_fixture", lambda c, h: True)
    monkeypatch.setattr(paper, "fetch_odds", lambda sport: [{
        "id": "x", "commence_time": ko, "home_team": "Arsenal", "away_team": "Chelsea",
        "bookmakers": [prices("pinnacle", 2.0, 3.5, 4.0), prices("soft", 2.3, 3.4, 3.8)]}])
    paper.signals(argparse.Namespace(leagues="E0", extra=False, hours=24, source="auto", file=None))
    return sorted(r["track"] for r in paper.read_ledger())


def test_model_track_only_logged_when_model_has_weight(tmp_path, monkeypatch, capsys):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    assert _signals_ledger(tmp_path / "a", monkeypatch, 0.0) == ["line"]
    assert _signals_ledger(tmp_path / "b", monkeypatch, 0.3) == ["line", "model"]
    capsys.readouterr()
    paper.today(argparse.Namespace(clean=True))
    out = capsys.readouterr().out
    assert "model weight 30% (1X2)" in out and "| model 52/25/23" in out
    import shortlist
    assert [(r["home"], r["h"]) for r in shortlist.saved_fixtures(24)] == [("Arsenal", 2.3)]


def test_espn_is_asked_by_month_not_by_range(monkeypatch):
    asked = []

    class Reply:
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: {"events": []})

    monkeypatch.setattr(paper.requests, "get", lambda url, params, **kw: asked.append(params["dates"]) or Reply())
    paper.espn_events("eng.1", datetime(2026, 12, 30), datetime(2027, 1, 2))
    assert asked == ["202612", "202701"]


def _cup_tie(status, home, away):
    """An ESPN competition: final scores after extra time, then goals per period."""
    side = lambda ha, x: {"homeAway": ha, "score": str(x[0]), "linescores": [{"displayValue": str(g)} for g in x[1:]]}
    return {"status": {"type": {"name": status}}, "competitors": [side("home", home), side("away", away)]}


def test_cup_ties_settle_on_90_minutes():
    # Leverkusen v Leipzig, 2 Dec 2026: 4-5 after extra time, 3-3 after 90 minutes
    assert core.score_90(_cup_tie("STATUS_FINAL_AET", (4, 1, 2, 0, 1), (5, 2, 1, 1, 1))) == (3, 3)
    # Guadalajara v Cruz Azul: level on penalties after two extra-time goals, 1-0 after 90 minutes
    assert core.score_90(_cup_tie("STATUS_FINAL_PEN", (2, 0, 1, 0, 1, 4), (1, 0, 0, 0, 1, 5))) == (1, 0)
    assert core.score_90(_cup_tie("STATUS_FULL_TIME", (2, 1, 1), (0, 0, 0))) == (2, 0)
    assert core.score_90(_cup_tie("STATUS_FINAL_AET", (2,), (1,))) is None      # no periods: never guess
    assert core.score_90(_cup_tie("STATUS_HALFTIME", (1, 1), (0, 0))) is None


def test_paper_bets_use_the_90_minute_score(monkeypatch):
    listed = _cup_tie("STATUS_FINAL_AET", (4,), (5,))
    for c, name in zip(listed["competitors"], ("Leverkusen", "Leipzig")):
        c["team"] = {"displayName": name}
    event = {"id": "7", "date": "2026-12-02T17:00Z", "competitions": [listed]}
    monkeypatch.setattr(paper, "espn_events", lambda *a: [event])
    monkeypatch.setattr(paper, "espn_final", lambda code, i: (3, 3) if i == "7" else None)
    start = paper.iso(event["date"])
    assert [g[3:] for g in paper.espn_scoreboard_scores("CDR", start, start)] == [(3, 3)]
