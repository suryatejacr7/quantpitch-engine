import argparse
import json
from datetime import timedelta

import pytest

import paper
from test_advice import row
from test_oddspapi import NOW


def bet(market, selection, odds="2.0", **x):
    return {"track": "line", "event_id": "e1", "market": market, "selection": selection, "league": "E0",
            "kickoff_utc": (NOW + timedelta(hours=5)).isoformat(), "home": "Arsenal", "away": "Leeds",
            "odds": odds, "units": "1", "status": "open", "clv": "", **x}


@pytest.mark.parametrize("market, selection, score, status, pnl", [
    ("dnb", "H", (2, 1), "won", 1), ("dnb", "H", (1, 1), "push", 0), ("dnb", "A", (2, 1), "lost", -1),
    ("dc", "1X", (1, 1), "won", 1), ("dc", "12", (1, 1), "lost", -1), ("dc", "X2", (2, 1), "lost", -1),
    ("btts", "Y", (1, 1), "won", 1), ("btts", "Y", (3, 0), "lost", -1), ("btts", "N", (0, 0), "won", 1),
    ("ou25", "O", (2, 1), "won", 1), ("ou25", "U", (2, 1), "lost", -1),
    ("ou4", "O", (3, 1), "push", 0), ("ou4", "O", (3, 2), "won", 1), ("ou4", "U", (2, 1), "won", 1),
    ("ou2.75", "O", (2, 1), "half won", 0.5), ("ou2.75", "O", (2, 0), "lost", -1), ("ou2.75", "O", (3, 1), "won", 1),
    ("ou2.75", "U", (2, 1), "half lost", -0.5),
    ("ou3.25", "O", (2, 1), "half lost", -0.5), ("ou3.25", "U", (2, 1), "half won", 0.5),
])
def test_every_bet_type_is_settled_with_refunds_and_halves(market, selection, score, status, pnl):
    r = bet(market, selection)
    no_close = dict.fromkeys(("ch", "cd", "ca", "co", "cu"))
    paper.settle_row(r, argparse.Namespace(hg=score[0], ag=score[1], **no_close))
    assert (r["status"], r["pnl"]) == (status, pnl)


def test_closing_value_of_a_bet_with_refund():
    r = bet("dnb", "H", "1.8")      # no margin: 50 / 25 / 25
    paper.settle_row(r, argparse.Namespace(hg=1, ag=0, ch=2.0, cd=4.0, ca=4.0, co=1.9, cu=1.9))
    assert r["close_p"] == pytest.approx(2 / 3, abs=1e-3) and r["clv"] == pytest.approx(0.75 * 0.2, abs=1e-3)
    r = bet("ou2.75", "O")          # the files only close the 2.5 line
    paper.settle_row(r, argparse.Namespace(hg=1, ag=0, ch=2.0, cd=4.0, ca=4.0, co=1.9, cu=1.9))
    assert r["clv"] == ""


def test_goals_come_last_but_are_still_shown_when_alone():
    more = {"book": {"dnb": [1.5, 3.0], "dc": [1.2, 1.2, 1.7], "ou": {"2.5": [2.1, 1.75]}}, "fair": {}}
    r = row(odds_h="2.06", p_o25="0.5", more=json.dumps(more))
    verdict, text = paper.advice(r)
    assert verdict == "BET" and text.startswith("Arsenal to win.")
    assert "Also passes: Over 2.5 goals, saved price 2.10" in text
    assert paper.advice({**r, "odds_h": "1.5"})[1].startswith("Over 2.5 goals.")


def test_signals_log_the_best_pick_of_each_bet_type(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    prices = lambda key, *o: {"key": key, "outcomes": [{"name": n, "price": p, **({"point": x} if x else {})}
                                                       for n, p, x in o]}
    event = {"id": "op1", "home_team": "Persija", "away_team": "Persib",
             "commence_time": (NOW + timedelta(hours=5)).isoformat(), "bookmakers": []}
    monkeypatch.setattr(paper, "parse_event", lambda e: {"1x2": {
        "sel": ["H", "D", "A"], "ref": paper.np.array([.5, .25, .25]), "cons": paper.np.array([.5, .25, .25]),
        "best": [2.1, 3.0, 3.0], "book": ["dafabet"] * 3}})
    monkeypatch.setattr(paper, "parse_more", lambda e: {
        "book": {"dnb": [1.6, 2.5], "dc": [1.4, 1.2, 2.2], "btts": [2.2, 1.6],
                 "ou": {"3.5": [2.2, 1.6], "2.75": [2.1, 1.7]}},
        "fair": {"btts": [.5, .5], "ou": {"3.5": [.5, .5], "2.75": [.5, .5]}}})
    monkeypatch.setattr(paper.oddspapi, "enabled", lambda: True)
    monkeypatch.setattr(paper.oddspapi, "board", lambda codes, at, hours: ({"IDN": [event]}, []))
    args = argparse.Namespace(leagues="IDN", extra=False, hours=24, source="auto", file=None)
    for _ in range(2):      # a second run adds nothing
        paper.signals(args)
        got = {(r["market"], r["selection"]) for r in paper.read_ledger()}
        assert got == {("1x2", "H"), ("dnb", "H"), ("dc", "X2"), ("btts", "Y"), ("ou3.5", "O")}
        assert len(paper.read_ledger()) == 5


def test_results_by_bet_type_and_one_stake_per_match(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    ko = (paper.now() + timedelta(hours=5)).isoformat()
    paper.write_ledger([
        bet("ou2.75", "O", status="half won", pnl="0.5"), bet("dnb", "H", status="push", pnl="0"),
        bet("dc", "1X", "1.5", status="won", pnl="0.5"), bet("1x2", "H", track="model", status="lost", pnl="-1"),
        bet("ou4", "O", ev="0.2", market_p="0.6", kickoff_utc=ko), bet("dnb", "A", ev="0.03", market_p="0.52", kickoff_utc=ko)])
    paper.report(argparse.Namespace())
    lines = {x[:14].strip(): x[14:].split() for x in capsys.readouterr().out.splitlines()}
    assert lines["Goals"][:8] == ["0", "1", "0", "0", "0", "1", "+0.50", "+50.0%"]
    assert lines["Draw No Bet"][:7] == ["0", "0", "1", "0", "0", "1", "+0.00"]
    assert lines["Win"][:7] == ["0", "0", "0", "0", "0", "0", "-"]
    paper.today(argparse.Namespace(bankroll=3100.0, kelly_frac=0.25))
    card = [x for x in capsys.readouterr().out.splitlines() if "Arsenal v Leeds" in x]
    assert [("₹" in x, "record" in x) for x in card if "Leeds Draw No Bet" in x] == [(True, False)]
    assert [("₹" in x, "record" in x) for x in card if "Over 4 goals" in x] == [(False, True)]
