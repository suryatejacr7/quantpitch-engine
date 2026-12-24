import case


def game(gf, ga, opp="9"):
    return {"gf": gf, "ga": ga, "opp_id": opp, "opp": f"Team {opp}"}


def test_goals_name_the_kind_of_match():
    strong, leaky, shy = [game(2, 0)] * 10, [game(0, 2)] * 10, [game(0, 0)] * 10
    assert case.answers(strong, leaky)[0] == {"scores": "yes", "opponent": "no"}
    assert case.answers([game(2, 1)] * 10, [game(1, 2)] * 10)[0] == {"scores": "yes", "opponent": "yes"}
    assert case.answers(shy, shy)[0] == {"scores": "doubtful", "opponent": "no"}
    assert case.answers(strong[:7], leaky) is None
    assert {(a, b) for a in ("yes", "doubtful", "unclear") for b in ("yes", "no", "unclear")} == set(case.SHAPES)


def test_form_is_read_against_the_opponents_faced():
    rating = {"1": 1700, "2": 1400, "today": 1500}
    hard = [game(0, 1, "1")] * 3 + [game(1, 0, "2")] * 7
    assert "looks worse than it is" in case.company(hard, rating, "today", "Reds")
    assert "All of them were against clearly stronger" in case.company(hard, rating, "today", "Reds")
    easy = [game(0, 3, "2")] + [game(1, 0, "1")] * 9
    assert "That was against clearly weaker" in case.company(easy, rating, "today", "Reds") and "0-3 against Team 2" in case.company(easy, rating, "today", "Reds")
    assert case.company([game(1, 0, "1")] * 10, rating, "today", "Reds") is None
    assert case.company(hard, {}, "today", "Reds") is None


def test_goal_order_must_match_the_score():
    play = lambda team: {"scoringPlay": True, "team": {"id": team}}
    summary = {"header": {"competitions": [{"details": [play("9"), {"scoringPlay": False}, play("5"), play("5")]}]}}
    assert case.goal_order(summary, "5", 2, 1) == [-1, 1, 1]
    assert case.goal_order(summary, "5", 3, 1) is None and case.goal_order(None, "5", 1, 0) is None


def test_leads_and_comebacks():
    text = case.leads([[-1, 1, 1], [1, -1], [1], []], "Reds")
    assert text == "In 4 recent matches Reds led and won 2 of 3, and came back from behind to win or draw in 1 of 1."
    assert "never led" in case.leads([[-1]], "Reds") and case.leads([], "Reds") is None


def test_lines_without_enough_matches_say_so():
    assert "NOT FOUND" in case.lines("Reds", "Blues", [game(1, 0)] * 3, [game(1, 0)] * 10)[0]
    text = " ".join(case.lines("Reds", "Blues", [game(2, 0)] * 10, [game(0, 2)] * 10))
    assert "Likely. They scored in 10 of their last 10, and Blues conceded in 10 of 10" in text and "straight win" in text


def test_missing_regulars_count_in_a_league_but_not_in_a_cup():
    assert [case.changed_team(n, False)[0] for n in (0, 3, 4, 5, 6, 11)] == [0, 0, 3, 3, 7, 7]
    assert case.changed_team(8, True)[0] == 0
    ten = [game(2, 0)] * 10
    assert "without 2 of their usual players" in case.lines("Reds", "Blues", ten, ten, missing=2)[-1]
    assert "line-up" not in " ".join(case.lines("Reds", "Blues", ten, ten)).split("Does")[-1]
