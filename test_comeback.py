import comeback
import live_board
import settle_live
import star_board as sb

FAIR = (0.65, 0.15, 0.60)


def live(score=(0, 1), minute=30, red=0):
    side = lambda n, g, r: {"name": n, "full_name": n, "g": g, "sot": 1, "sh": 2, "crn": 1, "red": r, "p": 6}
    return {"id": "7", "lg": "T1", "min": minute, "clk": f"{minute}'", "sigs": [],
            "H": side("Galatasaray", score[0], red), "A": side("Rizespor", score[1], 0)}


WATCH = [{"league": "T1", "home": "Galatasaray", "away": "Rizespor", "fav_side": "H", "fair": list(FAIR)}]
found = lambda m: comeback.alerts([m], WATCH, live_board.find_watch_entry)


def test_rates_reproduce_the_pre_match_chances():
    fav, opp = comeback.rates(*FAIR)
    assert 1.8 < fav < 2.4 and 0.7 < opp < 1.1


def test_chances_fall_with_time_and_match_history():
    early, late = comeback.chances(FAIR, 15), comeback.chances(FAIR, 60)
    assert early["win or draw"] > late["win or draw"] > late["win"]
    assert 0.55 < comeback.chances(FAIR, 38)["win or draw"] < 0.72      # 66% of 252 matches, minutes 31 to 45
    assert comeback.lowest(0.5) == 2.06


def test_alert_shows_the_good_price_and_the_break_even_price():
    assert comeback.two_prices(0.73, 1.45) == "good from 1.45, small stake from 1.37"
    assert comeback.two_prices(0.5, comeback.lowest(0.5)) == "good from 2.06, small stake from 2.00"
    text = found(live())[0]["text"]
    assert text.count("good from") == text.count("small stake from") == 3


def test_alert_only_when_the_strong_favourite_is_one_behind():
    assert found(live())[0]["team"] == "Galatasaray"
    for m in (live((1, 0)), live((0, 0)), live((0, 2)), live(minute=80), live(red=1)):
        assert not found(m)
    assert not comeback.alerts([live()], [{**WATCH[0], "fair": None}], live_board.find_watch_entry)


def test_alert_is_sent_once_and_logged_for_settlement(monkeypatch, tmp_path):
    monkeypatch.setattr(live_board, "LOG_FILE", tmp_path / "a.csv")
    sent, n = [], sb.Notifier(set(), sender=lambda title, text, priority: sent.append(title) or True)
    n.update_comebacks(found(live())), n.update_comebacks(found(live(minute=31)))
    assert len(sent) == 1 and sent[0].startswith("FAVOURITE BEHIND T1 30' Galatasaray 0-1")
    live_board.log_new_alerts([{**live(), "sigs": [found(live())[0]["signal"]]}])
    assert live_board.load_logged_keys() == {("7", "FAV_BEHIND -> Galatasaray")}
    row = {"score_h": 0, "score_a": 1, "signal_key": "FAV_BEHIND -> Galatasaray", "home": "Galatasaray", "away": "Rizespor"}
    assert settle_live.grade_alert(row, 1, 1)[:2] == ("1X", "WIN")


def test_plan_covers_cups_without_live_scores():
    row = {"home": "Galatasaray", "away": "Mus", "p_h": "0.87", "p_a": "0.04", "p_o25": "0.8", "flags": "mkt-only"}
    assert comeback.plan(row).startswith("Galatasaray (87% before kickoff): 15' 1.")
    assert comeback.plan({**row, "p_h": "0.5", "p_a": "0.25"}) is None


def test_comeback_rule_is_strong_favourite_early_and_not_late():
    strong, plain = (0.75, 0.10, 0.60), (0.62, 0.17, 0.55)
    assert comeback.still_favourite(strong, 30) and not comeback.still_favourite(plain, 65)
    alert = lambda fair, minute: comeback.alerts([live(minute=minute)], [{**WATCH[0], "fair": list(fair)}], live_board.find_watch_entry)[0]["text"]
    assert "comeback rule fits" in alert(strong, 30) and "does not fit" in alert(plain, 65)
