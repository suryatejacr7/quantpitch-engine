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
    monkeypatch.setattr(live_check, "slate_price", lambda m: None)


ITEM = {"match_id": "5", "competition_id": "2572", "time": "2026-12-25 7:50 PM", "club1": "Al Arabi", "club2": "Forte Virtus", "status_id": "3", "team1_score": "0", "team2_score": "1"}


class Feed:
    """Stands in for the UAE FA site. A match in play until `done`, then 2-1."""
    done, red = False, False

    def __call__(self, url):
        if "match_report" in url:
            player = {"attributes": {}, **({"rcard": {"time": "20"}} if self.red else {})}
            return {"match_report": {"team1": {"active": {"player": [player]}}, "team2": {"active": {"player": {"attributes": {}}}}}}
        end = {"status_id": "5", "team1_score": "2", "team2_score": "1"} if self.done else {}
        return {"matches": [{"items": [{**ITEM, **end}, {**ITEM, "competition_id": "2578"}]}]}


def board(feed, monkeypatch):
    monkeypatch.setattr(live_check, "slate_price", lambda m: BEFORE)
    return sb.SmallBoard(sb.Emirates(feed))


def test_favourite_behind_leads_with_both_to_score_and_is_saved_once(monkeypatch):
    b = board(Feed(), monkeypatch)
    a = b.scan(NOW)[0]
    assert (a["kind"], a["team"], a["bet"]) == (sb.FAV, "Al Arabi", "btts") and a["chance"] >= 0.70
    assert a["text"].index("Both teams to score") < a["text"].index("Al Arabi or draw")
    b.scan(NOW + timedelta(minutes=1))
    assert len(sb.saved()) == 1


def test_red_card_is_read_before_the_alert(monkeypatch):
    feed = Feed()
    feed.red = True
    assert board(feed, monkeypatch).scan(NOW) == [] and sb.saved() == []


def test_who_gets_an_alert():
    model = sb.live_model.load()
    kind = lambda goals, minute=25, before=BEFORE, reds=(0, 0), source="list": (
        x := sb.alert(sb.row("uae:1", "UAE2", minute, "", ("A", "B"), goals, reds), before, source, model)) and x["kind"]
    even = [0.42, 0.26, 0.32, 2.5, 0.58]
    assert kind((0, 1)) == kind((1, 2)) == sb.FAV
    assert kind((0, 1), minute=10, before=even) == sb.BOTH
    assert kind((0, 1), before=[0.55, 0.24, 0.21, 2.5, 0.5], source="results") == sb.FAV      # results alone stay closer to even
    for none in (kind((0, 0)), kind((1, 0), minute=60), kind((0, 1), minute=74), kind((1, 1)), kind((0, 1), minute=60, reds=(1, 0))):
        assert none is None


def test_a_dead_site_does_not_stop_the_board(capsys):
    def dead(url):
        raise OSError
    assert sb.SmallBoard(sb.Emirates(dead)).scan(NOW) == [] and "UAE FA not readable" in capsys.readouterr().out


def test_uae_clock_and_live_matches():
    assert [sb.uae_clock(x)[0] for x in (0, 31, 55, 65, 85, 130)] == [0, 30, 45, 45, 65, 90]
    (m,) = sb.Emirates(Feed()).live(NOW)
    assert (m["id"], m["lg"], m["min"], m["A"]["g"]) == ("uae:5", "UAE2", 29, 1)


def test_strength_from_results():
    played = [("Strong", "Weak", 4, 0), ("Weak", "Strong", 0, 3), ("Strong", "Mid", 2, 0), ("Mid", "Weak", 2, 1), ("Weak", "Mid", 1, 2), ("Mid", "Strong", 1, 2)] * 3
    p = sb.from_results(played, "Strong", "Weak")
    assert 0.6 < p[0] < 0.95 and abs(sum(p[:3]) - 1) < 1e-9
    assert sb.from_results(played, "Strong", "New club") is None


def test_results_are_filled_in(monkeypatch):
    feed = Feed()
    b = board(feed, monkeypatch)
    b.scan(NOW)
    feed.done = True
    b.settle(datetime.now(timezone.utc) + timedelta(hours=4))
    assert (sb.saved()[0]["ft"], sb.saved()[0]["result"]) == ("2-1", "1") and "1 of 1 won" in sb.record(sb.saved())


def test_phone_gets_it_once(monkeypatch):
    sent, n = [], star_board.Notifier(set(), sender=lambda title, text, priority: sent.append(title) or True)
    alerts = board(Feed(), monkeypatch).scan(NOW)
    n.update_small(alerts), n.update_small(alerts)
    assert sent == ["FAVOURITE BEHIND UAE2 about 29' Al Arabi 0-1 Forte Virtus"]

    class Broken:
        def scan(self):
            raise RuntimeError
    assert star_board._scan_small(Broken()) == []
