# <-- paste the test_upgrades.py code here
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

    paper.today(argparse.Namespace(bankroll=3900.0, kelly_frac=0.25))
    out_today = capsys.readouterr().out
    assert "Liverpool v Everton" in out_today and "₹" in out_today

    paper.report(argparse.Namespace())
    out_rep = capsys.readouterr().out
    assert "[live-board] settled 1 (1W 0P 0L | 100.0% ex-P)" in out_rep
