import pytest

import instinct
import live_check
import live_model
import scoreboard as sb

BEFORE = [0.65, 0.20, 0.15, 2.5, 0.60]


def match(score, minute, red=(0, 0)):
    return live_check.typed_match({"home": "Lions", "away": "Bears", "minute": str(minute), "league": "E0", "score_h": score[0], "score_a": score[1],
                                   "red_h": red[0], "red_a": red[1]})


def calls(n, won, chance=0.6):
    return [{**dict.fromkeys(sb.FIELDS, ""), "who": "surya", "chance": str(chance), "result": "won" if i < won else "lost"} for i in range(n)]


def test_strong_team_one_behind_fits_and_a_late_or_two_goal_deficit_does_not():
    strong = [0.80, 0.13, 0.07, 2.5, 0.65]
    fits = lambda m: [ok for ok, _ in instinct.reasons("home", strong, [0.6, 0.2, 0.2], m, live_now(m, strong))]
    assert all(fits(match((0, 1), 15)))
    assert not all(fits(match((0, 1), 75))) and not all(fits(match((0, 2), 15))) and not all(fits(match((0, 1), 15, (1, 0))))


def live_now(m, before):
    return {b: w / (w + l) for b, (w, l) in live_check.chances(m, before, live_model.load()).items() if w + l > 1e-6}


def test_answer_leads_with_the_decision_and_follows_the_price():
    say = lambda price, **x: instinct.answer("Lions", "Bears", "home", price, BEFORE, [0.6, 0.2, 0.2], **x)[0]
    assert say(1.60)[0].startswith("BET: Lions to win at 1.60") and say(1.50)[0].startswith("FAIR") and say(1.30)[0].startswith("SKIP")
    assert any("2 of 2 fit" in line for line in say(1.60))
    live = say(2.95, m=match((0, 1), 20))
    assert live[0].startswith("BET") and any("still likelier to win" in line for line in live)
    assert say(9.0, m=match((0, 1), 20))[0].startswith("SKIP")                 # too good to be true
    assert say(2.0, m=match((0, 1), 88))[0].startswith("NO ANSWER")


def test_surya_record_moves_the_chance_only_when_earned():
    assert sb.gut(calls(29, 29))[0] == 0
    assert sb.gut(calls(100, 60))[0] == pytest.approx(0)
    assert sb.gut(calls(100, 66))[0] == pytest.approx(0.03)
    assert sb.gut(calls(200, 190))[0] == 0.05 and sb.gut(calls(200, 20))[0] == -0.05
    ours = lambda rows: instinct.answer("Lions", "Bears", "home", 1.5, BEFORE, None, calls=rows)[0][0]
    assert "make it 65%" in ours(calls(20, 20)) and "make it 68%" in ours(calls(100, 66))


def test_two_matches_with_alike_names_are_not_guessed():
    rows = [{"home": "Al Ahli", "away": "Al Hilal"}, {"home": "Al Ahli", "away": "Al Hilal"}]
    assert instinct.find("Al Ahli", "Al Hilal", rows) is None and instinct.find("Al Ahli", "Al Hilal", rows[:1])
