import json
from collections import defaultdict

import paper
import picks
import settle_live


def row(**x):
    return {"kickoff_utc": "2026-12-23T12:00:00+00:00", "league": "E0", "home": "Arsenal", "away": "Leeds", "flags": "",
            "p_h": "0.5", "p_d": "0.25", "p_a": "0.25", "odds_h": "2.0", "odds_d": "3.0", "odds_a": "3.0", **x}


def ready(**x):
    r = row(**x)
    return {**r, "f_h": r["p_h"], "f_d": r["p_d"], "f_a": r["p_a"]}


def test_words_match_the_grade_in_todays_picks():
    grade, text = picks.advice(ready(odds_h="2.04"), 150, 2500)
    assert grade == picks.choose(ready(odds_h="2.04"))[0] == "BET" and "Arsenal to win, not below 2.00" in text and "₹150" in text
    grade, text = picks.advice(ready(odds_h="1.98"))
    assert (grade, text) == ("SKIP", "the price is slightly short.")
    assert picks.advice(ready(odds_h="1.80")) == ("SKIP", "no bet at a good enough price.")
    grade, text = picks.advice(ready(odds_h="1.62", p_h="0.6", p_d="0.22", p_a="0.18", odds_d="4.2", odds_a="5.2"))
    assert grade == "PLAN" and text.startswith("Arsenal to win at 1.62, not below 1.59 (we make it 60%)")
    assert "Check team news" not in text and "check team news" in picks.advice(ready(odds_h="2.04", flags="CHECK NEWS"))[1]


def test_no_bet_without_pinnacle():
    assert picks.advice(row(odds_h="9.0", flags="no Pinnacle 1X2 | no Pinnacle O2.5")) == ("SKIP", "no usable price.")


def test_missing_bookmaker_price_names_the_side_and_price_to_look_for():
    r = ready(home="Madura United", away="Persita Tangerang", league="IDN", p_h="0.2685", p_d="0.2634",
              p_a="0.4681", odds_h="", odds_d="", odds_a="", p_o25="0.5399")
    grade, text = picks.advice(r)
    assert grade == "SKIP" and "no Dafabet price saved. Persita Tangerang" in text and "is worth it from" in text
    five = picks.lowest_prices(r)
    assert "Persita Tangerang to win 2.14 (no price saved)" in five and "Madura" not in five
    assert "Persita Tangerang Draw No Bet" in five and "Persita Tangerang or draw" in five and "our estimate" in five


def _event(dnb=(1.5, 2.4), btts_pin=None):
    market = lambda key, *o: {"key": key, "outcomes": [dict(zip(("name", "price", "point"), x)) for x in o]}
    pin = [market("totals", ("Over", 1.9, 2.75), ("Under", 1.95, 2.75), ("Over", 2.2, 3.0), ("Under", 1.7, 3.0))]
    if btts_pin:
        pin.append(market("btts", ("Yes", btts_pin[0]), ("No", btts_pin[1])))
    return {"home_team": "Arsenal", "away_team": "Leeds", "bookmakers": [
        {"key": "pinnacle", "markets": pin},
        {"key": "dafabet", "markets": [
            market("draw_no_bet", ("Arsenal", dnb[0]), ("Leeds", dnb[1])), market("btts", ("Yes", 5.0), ("No", 1.1)),
            market("double_chance", ("1X", 1.3), ("12", 1.3), ("X2", 1.9)),
            market("totals", ("Over", 2.0, 3.0), ("Under", 1.8, 3.0))]}]}


def test_other_bet_types_use_the_same_value_rule():
    more = lambda **k: json.dumps(paper.parse_more(_event(**k)))
    r = ready(p_o25="0.55")                                  # Arsenal .50 / draw .25 / Leeds .25
    dnb = lambda price: next(o for o in paper.options({**r, "more": more(dnb=(price, 2.4))}) if o["name"] == "Arsenal Draw No Bet")
    assert dnb(1.54)["low"] == 1.54 and dnb(1.54)["value"] > 0.0199 > dnb(1.53)["value"]      # .5 * odds + .25 - 1
    assert picks.advice({**r, "odds_h": "1.9", "more": more(dnb=(1.60, 2.4))})[1].startswith("Arsenal Draw No Bet, not below 1.54")
    five = picks.lowest_prices({**r, "more": more()})
    assert "Arsenal or draw 1.34 (now 1.30)" in five and "Under 3 goals 1.76 (now 1.80)" in five


def test_btts_is_a_bet_only_against_a_pinnacle_price():
    r = ready(p_o25="0.55", odds_h="1.5")
    estimate = {**r, "more": json.dumps(paper.parse_more(_event()))}
    assert picks.advice(estimate)[0] != "BET" and "our estimate" in picks.lowest_prices(estimate)
    event = _event(btts_pin=(1.8, 2.05))
    for side, price in zip(event["bookmakers"][1]["markets"][1]["outcomes"], (2.0, 1.8)):
        side["price"] = price
    priced = {**r, "more": json.dumps(paper.parse_more(event))}
    assert picks.advice(priced)[0] == "BET" and picks.advice(priced)[1].startswith("BTTS Yes, not below")


def test_draw_is_never_a_pick():
    good_draw = ready(odds_h="1.75", odds_a="3.5", odds_d="4.2")
    assert "Draw" not in (picks.advice(good_draw)[1] + picks.lowest_prices(good_draw)).replace("Draw No Bet", "")


def test_whole_and_quarter_goal_lines_return_part_of_the_stake():
    assert paper._refund(2.5, 2.7) == 0
    assert abs(paper._refund(3.0, 2.7) - 0.2205) < 1e-3
    assert paper._refund(2.75, 2.7) == paper._refund(3.0, 2.7) / 2 == paper._refund(3.25, 2.7)


def test_slate_row_marks_markets_without_pinnacle():
    m = {"sel": ["H", "D", "A"], "ref": None, "cons": [.5, .25, .25], "best": [2, 3, 3], "book": [""] * 3}
    r = paper._build_slate_row("E0", paper.now(), "A", "B", None, {"1x2": m}, {})
    assert "no Pinnacle 1X2" in r["flags"] and "no Pinnacle O2.5" in r["flags"]


def test_live_results_explain_small_samples(capsys):
    stats = defaultdict(dict, {"EARLY_PUSH": {"WIN": 13, "PUSH": 9, "LOSS": 2, "SCORED": 21}})
    settle_live.explain(stats)
    out = capsys.readouterr().out
    assert "13 of 15 won live. Too few to trust. Longer test: 58% of 416." in out
