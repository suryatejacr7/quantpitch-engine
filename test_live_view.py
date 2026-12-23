import csv
import json

import pytest

import live_board
import live_check
import live_view
import star_board as sb

STRONG_HOME = [0.75, 0.15, 0.10, 2.5, 0.65]


def match(score=(0, 0), minute=30, red=(0, 0), i="1", shots=(8, 5)):
    side = lambda n, k: {"name": n, "full_name": n, "g": score[k], "sot": 4 - k, "sh": shots[k], "crn": 3, "red": red[k], "p": 20}
    return {"id": i, "lg": "E0", "min": minute, "clk": f"{minute}'", "sigs": [], "H": side("Lions", 0), "A": side("Bears", 1)}


@pytest.fixture
def view(monkeypatch, tmp_path):
    monkeypatch.setattr(live_view, "PRICES", tmp_path / "live_prices.csv")
    monkeypatch.setattr(live_check, "price_before", lambda m, typed=None: (STRONG_HOME, "ESPN") if m["id"] == "1" else (None, ""))
    return live_view.View()


def test_star_chance_counts_how_strong_the_teams_are(view):
    push = lambda team: sb.review(match(), f"EARLY_PUSH -> {team}: ML / DNB / Next Goal", {}, True, view)
    strong, weak = push("Lions"), push("Bears")
    assert strong["verified"] and strong["chance"] > 0.8 and strong["bet"] == "home-dnb"
    assert not weak["verified"] and weak["chance"] < 0.3 and weak["min_odds"] > 3
    assert strong["min_odds"] == view.lowest(match(), strong["chance"])         # one lowest price for the board and Quick live check


def test_star_without_a_price_from_before_kickoff_is_never_verified(view):
    r = sb.review(match(i="2"), "OPEN_GAME -> Over 0.5 Goals", {"OPEN_GAME": (700, 600, 0.6)}, True, view)
    assert r["chance"] > 0.7 and not r["verified"] and any("rough estimate" in c for c in r["cons"]) and r["also"] == ""


def test_price_is_asked_for_once(view, monkeypatch):
    asked = []
    monkeypatch.setattr(live_check, "price_before", lambda m, typed=None: asked.append(m["id"]) or (None, ""))
    for _ in range(3):
        view.price(match(i="9"))
    assert asked == ["9"]


def test_every_match_on_the_board_can_give_a_comeback_alert(view, monkeypatch, capsys):
    monkeypatch.setattr(live_board, "scan_once", lambda: [match((0, 1))])
    monkeypatch.setattr(live_board, "load_live_watch", lambda: [])
    monkeypatch.setattr(live_board, "log_new_alerts", lambda rows: 0)
    monkeypatch.setattr(live_view, "ask_prices", lambda m: {"home-dc": 1.5, "home": 2.4})
    behind = sb.scan({}, {}, view)[2]
    assert [b["team"] for b in behind] == ["Lions"] and "comeback rule fits" in behind[0]["text"]
    sb.scan({}, {}, view)
    assert [(r["signal_key"], r["price"]) for r in live_view.saved()] == [("FAV_BEHIND-dc", "1.5"), ("FAV_BEHIND", "2.4")]     # once each
    assert view.favourite(match((1, 0))) is None and view.favourite(match((0, 2))) is None and view.favourite(match((0, 1), i="2")) is None


def test_draftkings_live_prices():
    side = lambda v: {"moneyLine": v}
    row = {"provider": {"name": "DraftKings - Live Odds"}, "homeTeamOdds": side(-120), "drawOdds": side(260), "awayTeamOdds": side(380),
           "overUnder": 2.5, "overOdds": -110, "underOdds": -110}
    p = live_view.live_prices({"odds": [row]})
    assert p["home"] == 1.83 and p["over-2.5"] == 1.91 and 1 < p["home-dc"] < p["home-dnb"] < p["home"]
    assert live_view.live_prices({"odds": [{**row, "homeTeamOdds": side(None)}]}).keys() == {"over-2.5", "under-2.5"}
    assert live_view.live_prices({"odds": [{"provider": {"name": "DraftKings"}}]}) == live_view.live_prices({}) == {}


def test_money_line_uses_the_price_at_the_alert(view, capsys):
    live_view.save(match((0, 1)), "FAV_BEHIND-dc", "home-dc", 0.7, 1.48, 1.5)
    live_view.save(match((0, 1)), "FAV_BEHIND", "home", 0.45, 2.3, 2.0)
    live_view.save(match((0, 1)), "OPEN_GAME", "over-1.5", 0.9, 1.17, 0)            # no live price: left out
    rows = [{"match_id": "1", "ft_score": "1-1"}]
    assert [round(x, 2) for _, x in live_view.profit(rows)] == [0.5, -1]
    live_view.print_profit(rows)
    out = capsys.readouterr().out
    assert "every alert: 2 bets" in out and "lowest price or higher: 1 bets" in out and "₹+50.0" in out
