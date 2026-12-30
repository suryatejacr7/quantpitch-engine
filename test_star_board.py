import csv
import json

import live_board
import star_board as sb


def match(minute=50, h=(1, 4, 8), a=(1, 4, 6), red=(0, 0)):
    side = lambda name, v, r: {"name": name, "full_name": name, "g": v[0], "sot": v[1], "sh": v[2], "crn": 3,
                               "red": r, "p": v[1] * 3 + v[2] + 4.5}
    return {"id": "1", "lg": "BRA", "min": minute, "clk": f"{minute}'",
            "H": side("Santos", h, red[0]), "A": side("Bahia", a, red[1])}


RECORDS = {"OPEN_GAME": (500, 370, 0.64)}


def test_baseline_behaves():
    assert sb.baseline("OPEN_GAME", 20, 0, 0) > sb.baseline("OPEN_GAME", 75, 0, 0)
    assert abs(sb.baseline("EARLY_PUSH", 30, 0, 0) - 0.5) < 1e-6      # level game, draw refunded
    assert sb.baseline("TRAILING_SIEGE", 30, 0, 1) < 0.5
    assert sb.baseline("OPEN_BTTS", 40, 1, 0) > sb.baseline("OPEN_BTTS", 40, 0, 0)


def test_chance_needs_a_record_to_move():
    assert sb.chance("OPEN_GAME", 0.6, {}) == 0.6
    small, big = {"X": (3, 3, 0.6)}, {"X": (300, 270, 0.6)}
    assert 0.6 < sb.chance("X", 0.6, small) < sb.chance("X", 0.6, big)


def test_verified_needs_chance_and_second_look():
    text = "OPEN_GAME -> Over 2.5 Goals"
    assert not sb.review(match(), text, RECORDS, held=False)["verified"]
    good = sb.review(match(), text, RECORDS, held=True)
    assert good["verified"] and good["market"] == "Over 2.5"
    assert abs(good["min_odds"] * good["chance"] - 1.03) < 1e-9
    assert f"good from {good['min_odds']:.2f}, small stake from " in sb.bet_line(good)
    assert not sb.review(match(minute=78), text, RECORDS, held=True)["verified"]


def test_notifier_sends_once_then_again_when_verified_and_retries():
    sent, up = [], [False]
    n = sb.Notifier(set(), sender=lambda title, text, priority: up[0] and (sent.append(title) or True))
    star = sb.review(match(), "OPEN_GAME -> Over 2.5 Goals", RECORDS, held=False)
    good = sb.review(match(), "OPEN_GAME -> Over 2.5 Goals", RECORDS, held=True)
    n.update([star])                       # offline: nothing sent, so it is tried again
    up[0] = True
    for r in (star, star, good, good):
        n.update([r])
    assert [t.split()[0] for t in sent] == ["*", "VERIFIED"]


def test_live_board_is_unchanged_and_star_section_follows(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(live_board, "LEAGUES", [("BRA", "bra.1")])
    monkeypatch.setattr(live_board, "LOG_FILE", tmp_path / "board_alerts.csv")
    monkeypatch.setattr(live_board, "WATCH_FILE", tmp_path / "none.json")
    monkeypatch.setattr(live_board, "fetch_league", lambda item: [match()])
    _, seen, _ = sb.scan(RECORDS, {})
    reviews, _, _ = sb.scan(RECORDS, seen)
    out = capsys.readouterr().out
    assert ">>> OPEN_GAME -> Over 2.5 Goals" in out and "=== VERIFIED (1 of 1 stars)" in out
    assert reviews[0]["verified"]


def test_failed_league_is_reported(monkeypatch):
    def broken(*a, **k):
        raise OSError
    monkeypatch.setattr(live_board.urllib.request, "urlopen", broken)
    live_board.FAILED.clear()
    assert live_board.fetch_league(("BRA", "bra.1")) == [] and live_board.FAILED == {"BRA"}


def test_record_adds_only_alerts_settled_after_the_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "RECORD", tmp_path / "r.json")
    monkeypatch.setattr(sb, "SETTLED", tmp_path / "s.csv")
    sb.RECORD.write_text(json.dumps({"through": "2026-12-22", "signals": {"OPEN_GAME": [10, 7, 0.6]}}))
    row = {"minute": 50, "home": "A", "away": "B", "alert_score": "1-1", "signal_key": "OPEN_GAME", "outcome": "WIN"}
    with sb.SETTLED.open("w", newline="") as f:
        w = csv.DictWriter(f, ["logged_at_ist", *row])
        w.writeheader()
        w.writerows([{"logged_at_ist": "2026-12-20 20:00:00", **row}, {"logged_at_ist": "2026-12-24 20:00:00", **row}])
    assert sb.load_records()["OPEN_GAME"][:2] == (11, 8)


def test_both_boards_cover_every_live_league_without_odds_calls():
    from core import LEAGUES, LIVE_LEAGUES
    assert dict(live_board.LEAGUES) == LIVE_LEAGUES and set(LEAGUES) < set(LIVE_LEAGUES)
    assert len(set(LIVE_LEAGUES.values())) == len(LIVE_LEAGUES) == 56
    source = open(live_board.__file__, encoding="utf-8").read().lower()
    assert "odds-api" not in source and "oddspapi" not in source and "odds_api" not in source


def test_star_in_a_league_that_failed_its_test_is_never_verified():
    records = {"OPEN_GAME": (700, 495, 0.64)}
    side = lambda n: {"name": n, "g": 1, "sot": 4, "red": 0}
    look = lambda lg: sb.review({"id": "1", "lg": lg, "min": 30, "H": side("A"), "A": side("B")}, "OPEN_GAME -> Over 2.5 Goals", records, True)
    assert look("E0")["verified"] and look("IND2")["verified"] and not look("AUSW")["verified"]
    assert any("could not be tested" in c for c in look("IND2")["cons"])


def test_the_board_asks_for_the_match_day_in_new_york():
    from datetime import datetime, timezone
    days = lambda *t: live_board.espn_days(datetime(2026, 12, 30, *t, tzinfo=timezone.utc))
    assert days(6, 0) == ["20261230", "20261229"]       # 11:30 IST: matches from before midnight in New York may still be on
    assert days(19, 0) == ["20261230"] and days(3, 0) == ["20261229"]
