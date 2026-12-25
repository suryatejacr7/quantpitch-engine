import json
from datetime import datetime, timedelta, timezone

import pytest

import live_check
import small_board as sb
import star_board

NOW = datetime(2026, 12, 25, 16, 20, tzinfo=timezone.utc)
BEFORE = [0.70, 0.18, 0.12, 2.5, 0.60]


@pytest.fixture(autouse=True)
def files(monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "LOG", tmp_path / "small_alerts.csv")
    monkeypatch.setattr(sb, "USED", tmp_path / "used.json")
    monkeypatch.setattr(live_check, "slate_price", lambda m: None)


def fixture(i=1, country="Algeria", league="Ligue 1", short="1H", minute=30, goals=(0, 1), events=(), start=NOW - timedelta(minutes=30)):
    return {"fixture": {"id": i, "date": start.isoformat(), "status": {"short": short, "elapsed": minute}}, "league": {"country": country, "name": league},
            "teams": {"home": {"id": 10, "name": "MC Alger"}, "away": {"id": 20, "name": "Paradou"}}, "goals": {"home": goals[0], "away": goals[1]},
            "score": {"fulltime": {"home": 2, "away": 1}}, "events": list(events)}


ODDS = [{"bookmakers": [{"bets": [{"name": "Match Winner", "values": [{"value": "Home", "odd": "1.36"}, {"value": "Draw", "odd": "4.60"}, {"value": "Away", "odd": "9.00"}]},
                                  {"name": "Goals Over/Under", "values": [{"value": "Over 2.5", "odd": "1.90"}, {"value": "Under 2.5", "odd": "1.90"}]}]}]}]


class Feed:
    """Stands in for API-Football and counts what is asked."""
    def __init__(self, live=None, errors=None):
        self.calls, self.now, self.errors = [], live if live is not None else [fixture()], errors

    def __call__(self, url, headers=None):
        self.calls.append(url)
        body = ODDS if "/odds" in url else [fixture(short="FT")] if "ids=" in url else self.now
        return {"response": [] if self.errors else body, "errors": self.errors or []}, {}


class NoUae:
    live = staticmethod(lambda now: [])


def board(feed):
    return sb.SmallBoard(emirates=NoUae(), api=sb.ApiFootball("k", feed))


def test_favourite_behind_leads_with_both_to_score_and_is_saved_once():
    feed = Feed()
    b = board(feed)
    a = b.scan(NOW)[0]
    assert (a["kind"], a["team"], a["bet"]) == (sb.FAV, "MC Alger", "btts") and a["chance"] >= 0.70
    assert a["text"].index("Both teams to score") < a["text"].index("MC Alger or draw")
    b.scan(NOW + timedelta(minutes=16))
    assert len(sb.saved()) == 1 and sum("/odds" in c for c in feed.calls) == 1      # the price is asked for once


def test_who_gets_an_alert():
    model = sb.live_model.load()
    kind = lambda goals, minute=25, before=BEFORE, reds=(0, 0), source="prices": (
        x := sb.alert(sb.row("api:1", "ALG", minute, "", ("A", "B"), goals, reds), before, source, model)) and x["kind"]
    even = [0.42, 0.26, 0.32, 2.5, 0.58]
    assert kind((0, 1)) == kind((1, 2)) == sb.FAV
    assert kind((0, 1), minute=10, before=even) == sb.BOTH
    assert kind((0, 1), before=[0.55, 0.24, 0.21, 2.5, 0.5], source="results") == sb.FAV      # results alone stay closer to even
    for none in (kind((0, 0)), kind((1, 0), minute=60), kind((0, 1), minute=74), kind((1, 1)), kind((0, 1), minute=60, reds=(1, 0))):
        assert none is None


def test_only_the_wanted_leagues():
    code = lambda country, name: sb.code_of({"country": country, "name": name})
    assert code("Algeria", "Ligue 1") == "ALG" and code("Thailand", "Thai League 1") == "THA" and code("Turkey", "1. Lig") == "TUR2"
    for country, name in (("Algeria", "U21 League 1"), ("England", "Premier League"), ("Saudi-Arabia", "Pro League"), ("Vietnam", "V.League 1 Women"), ("Poland", "III Liga - Group 1")):
        assert code(country, name) is None


def test_requests_never_pass_the_daily_limit():
    start = datetime(2026, 12, 25, 6, 0, tzinfo=timezone.utc)
    feed = Feed([fixture(i, start=start + timedelta(minutes=30 * i)) for i in range(30)])
    b, asked = board(feed), []
    for minute in range(0, 17 * 60 + 59):
        now = start + timedelta(minutes=minute)
        n = len(feed.calls)
        b.scan(now)
        asked += [now] * any("live=" in c for c in feed.calls[n:])
    assert len(feed.calls) <= sb.DAY_LIMIT - sb.KEEP
    assert min(y - x for x, y in zip(asked, asked[1:])) >= timedelta(minutes=sb.FASTEST)
    assert asked[-1] > start + timedelta(hours=15)          # still looking at the last matches
    assert json.loads(sb.USED.read_text())["all"] == len(feed.calls)


def test_a_wrong_key_or_dead_site_neither_stops_the_board_nor_burns_requests(capsys):
    feed = Feed(errors={"token": "Error/Missing application key."})
    b = board(feed)
    for minute in range(10):
        assert b.scan(NOW + timedelta(minutes=minute)) == []
    assert len(feed.calls) == 1 and "Missing application key" in capsys.readouterr().out

    def dead(*a):
        raise OSError
    b = sb.SmallBoard(key="", emirates=sb.Emirates(dead))
    assert b.scan(NOW) == [] and "UAE FA not readable" in capsys.readouterr().out


def test_red_cards_and_extra_time():
    red = {"type": "Card", "detail": "Red Card", "team": {"id": 10}}
    assert sb.api_match(fixture(events=[red]))["H"]["red"] == 1
    assert sb.api_match(fixture(short="ET", minute=95)) is None and sb.api_match(fixture(short="HT", minute=45))["min"] == 45


def test_uae_clock_and_live_matches():
    assert [sb.uae_clock(x)[0] for x in (0, 31, 55, 65, 85, 130)] == [0, 30, 45, 45, 65, 90]
    item = {"match_id": "5", "competition_id": "2572", "time": "2026-12-25 7:50 PM", "club1": "Al Arabi", "club2": "Forte Virtus", "team1_score": "0", "team2_score": "1"}
    feed = lambda url: ({"matches": [{"items": [{**item, "status_id": "3"}, {**item, "status_id": "5"}, {**item, "competition_id": "2578", "status_id": "3"}]}]}, {})
    (m,) = sb.Emirates(feed).live(NOW)
    assert (m["id"], m["lg"], m["min"], m["A"]["g"]) == ("uae:5", "UAE2", 29, 1)


def test_strength_from_results():
    played = [("Strong", "Weak", 4, 0), ("Weak", "Strong", 0, 3), ("Strong", "Mid", 2, 0), ("Mid", "Weak", 2, 1), ("Weak", "Mid", 1, 2), ("Mid", "Strong", 1, 2)] * 3
    p = sb.from_results(played, "Strong", "Weak")
    assert 0.6 < p[0] < 0.95 and abs(sum(p[:3]) - 1) < 1e-9
    assert sb.from_results(played, "Strong", "New club") is None


def test_results_are_filled_in():
    b = board(Feed())
    b.scan(NOW)
    b.settle(datetime.now(timezone.utc) + timedelta(hours=4))
    assert (sb.saved()[0]["ft"], sb.saved()[0]["result"]) == ("2-1", "1") and "1 of 1 won" in sb.record(sb.saved())


def test_phone_gets_it_once(monkeypatch):
    sent, n = [], star_board.Notifier(set(), sender=lambda title, text, priority: sent.append(title) or True)
    alerts = board(Feed()).scan(NOW)
    n.update_small(alerts), n.update_small(alerts)
    assert sent == ["FAVOURITE BEHIND ALG 30' MC Alger 0-1 Paradou"]

    class Broken:
        def scan(self):
            raise RuntimeError
    assert star_board._scan_small(Broken()) == []
