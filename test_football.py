import json
from datetime import date

import numpy as np
import pytest

import football as fb
import match_sheet


def game(i, home, away, hg, ag, on=(5, 3), lg="E0"):
    side = lambda t, n: {"id": t, "name": f"Team {t}", "on": n}
    return {"id": str(i), "lg": lg, "date": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}T15:00Z", "neutral": False, "hg": hg, "ag": ag,
            "home": side(home, on[0]), "away": side(away, on[1])}


@pytest.fixture
def season():
    """A beats everyone, D loses to everyone, B and C are equal."""
    power, rows = {"A": 3, "B": 1, "C": 1, "D": 0}, []
    for n in range(8):
        for h in power:
            for a in power:
                if h != a:
                    rows.append(game(len(rows), h, a, power[h], power[a], (3 + 2 * power[h], 3 + 2 * power[a])))
    return rows


@pytest.fixture
def model(season, tmp_path, monkeypatch):
    """A Model on the made-up season, with no downloads."""
    monkeypatch.setattr(fb, "RATINGS", tmp_path / "r.json")
    fb.replay_all(season[:50])[1].save(season[50]["date"])
    monkeypatch.setattr(fb, "results", lambda since: [m for m in season if m["date"] >= since])
    return fb.Model()


def test_inputs_never_use_the_match_itself_or_later_ones(season):
    before = fb.replay_all(season)[0]
    season[40] = {**season[40], "hg": 9, "ag": 0}
    after = fb.replay_all(season)[0]
    assert before[:41] == after[:41] and before[41:] != after[41:]


def test_saved_ratings_plus_new_matches_equal_a_full_run(model, season):
    full = fb.replay_all(season)[1]
    assert model.ratings.team["A"]["elo"] == pytest.approx(full.team["A"]["elo"], abs=0.01)
    assert model.ratings.team["D"]["n"] == full.team["D"]["n"]


def test_the_stronger_team_gets_the_better_chance(model):
    p = model.chances("A", "D")
    assert sum(p) == pytest.approx(1) and p[0] > 0.7
    at_home, neutral, away = model.chances("B", "C")[0], model.chances("B", "C", neutral=True)[0], model.chances("C", "B")[2]
    assert at_home > neutral > away
    assert model.chances("A", "never seen") is None


def test_fit_learns_which_side_wins(season):
    looks = fb.replay_all(season)[0]
    y = np.array([0 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 2 for m in season])
    p = fb._chances(fb.fit(looks, y), *fb._matrix(looks))
    assert (p[40:].argmax(1) == y[40:]).mean() > 0.7


def test_names_shared_by_two_clubs_need_the_league(model):
    model.names["liverpool"] = ["e", "w", "u"]
    model.ratings.where |= {"e": "E0", "w": "WSL"}
    assert model.find("Liverpool", "E0") == model.find("Liverpool", "EFL") == "e"      # the English cup finds the English club
    assert model.find("Liverpool", "WSL") == "w" and model.find("Liverpool", "LIB") is None and model.find("Nobody") is None
    model.names["alahli"], model.names["alain"] = ["k", "x"], ["k"]
    model.ratings.where["k"] = "KSA"
    assert model.find("Al Ahli", "SSC") == "k" and model.find("Al Ahli") is None        # without a league it must not guess
    assert model.find("Al Ain", "UAE") is None                                          # a Saudi club is not an Emirati one


def test_warning_needs_a_ten_point_gap():
    assert fb.warning([0.55, 0.25, 0.20], [0.40, 0.25, 0.35]) == 0
    assert fb.warning([0.20, 0.25, 0.55], [0.35, 0.25, 0.40]) == 2
    assert fb.warning([0.45, 0.25, 0.30], [0.40, 0.25, 0.35]) is None


def test_parse_takes_the_90_minute_score_and_drops_empty_figures():
    def side(where, score, halves, shots):
        return {"homeAway": where, "score": score, "team": {"id": where, "displayName": where}, "linescores": [{"displayValue": h} for h in halves],
                "statistics": [{"name": "totalShots", "displayValue": shots}, {"name": "shotsOnTarget", "displayValue": "4"}]}
    e = {"id": "1", "date": "2026-12-01T20:00Z", "competitions": [{"status": {"type": {"name": "STATUS_FINAL_AET"}}, "competitors": [
        side("home", "3", ["1", "0", "2"], "12"), side("away", "1", ["0", "1", "0"], "0")]}]}
    m = fb.parse("FAC", e)
    assert (m["hg"], m["ag"]) == (1, 1) and m["home"]["on"] == 4 and m["away"]["on"] is None


def test_old_months_are_read_once_and_a_dead_feed_keeps_them(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "STORE", tmp_path)
    asked = []
    monkeypatch.setattr(fb, "get", lambda url: asked.append(url) or {})
    (tmp_path / "E0_202601.json").write_text(json.dumps([game(1, "A", "B", 1, 0)]))
    assert len(fb.month_results("E0", "202601", fresh=False)) == 1 and not asked
    assert len(fb.month_results("E0", "202601", fresh=True)) == 1 and len(asked) == 1
    assert fb.month_results("E0", "202602", fresh=True) == [] and not (tmp_path / "E0_202602.json").exists()
    assert list(fb.months(date(2024, 2, 1)))[-2:] == ["202401", "202402"]


def test_the_match_sheet_warns_without_showing_a_price(model):
    line = lambda h, d, a: {"odds": [{"provider": {"name": "Book"}, "homeTeamOdds": {"moneyLine": h}, "drawOdds": {"moneyLine": d}, "awayTeamOdds": {"moneyLine": a}}]}
    text = "\n".join(match_sheet.football_lines(("Alpha", "Delta"), ("A", "D"), None, line(150, 230, 180), model))
    assert "WARNING:** the bookmakers rate Alpha much lower" in text and "2.5" not in text
    assert "no big disagreement" in "\n".join(match_sheet.football_lines(("Alpha", "Delta"), ("A", "D"), None, line(-900, 900, 1800), model))
    assert match_sheet.MISSING in "\n".join(match_sheet.football_lines(("Alpha", "X"), ("A", "x"), None, None, model))


def test_bookmaker_names_find_the_same_club(model):
    for t, name, code in (("j", "Newcastle Jets", "AUS"), ("jw", "Newcastle Jets", "AUSW"), ("g", "Racing Genk", "B1"), ("h", "Heart of Midlothian", "SC0")):
        model.names[fb._plain(name)].append(t)
        model.ratings.where[t] = code
    assert model.find("Newcastle United Jets", "AUS") == "j" and model.find("Newcastle United Jets", "AUSW") == "jw"
    assert model.find("Genk", "B1") == "g" and model.find("Hearts", "SC0") == "h" and model.find("Hearts", "E0") is None
