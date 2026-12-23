import json
from collections import defaultdict

import paper
import settle_live


def row(**x):
    return {"kickoff_utc": "2026-12-23T12:00:00+00:00", "league": "E0", "home": "Arsenal", "away": "Leeds", "flags": "",
            "p_h": "0.5", "p_d": "0.25", "p_a": "0.25", "odds_h": "2.0", "odds_d": "3.0", "odds_a": "3.0", **x}


def test_bet_only_when_the_value_rule_passes():
    assert paper.advice(row(odds_h="2.04"))[0] == "BET"             # exactly +2%
    verdict, text = paper.advice(row(odds_h="2.03"))
    assert verdict == "WAIT FOR PRICE" and "Arsenal to win at 2.04 or higher (saved price 2.03" in text
    assert paper.advice(row(odds_h="1.80"))[0] == "SKIP"
    assert paper.advice(row(p_h="0.75", p_d="0.15", p_a="0.1", odds_h="1.44"))[0] != "BET"     # under MIN_ODDS
    assert paper.advice(row(p_a="0.22", p_d="0.28", odds_a="5.0"))[0] != "BET"                 # over MAX_ODDS


def test_no_bet_without_pinnacle():
    flags = "no Pinnacle 1X2 | no Pinnacle O2.5"
    assert paper.advice(row(odds_h="9.0", flags=flags))[0] == "SKIP"


def test_missing_bookmaker_price_names_the_side_and_price_to_look_for():
    r = row(home="Madura United", away="Persita Tangerang", p_h="0.3185", p_d="0.2634",
            p_a="0.4181", odds_h="", odds_d="", odds_a="", p_o25="0.5399")
    verdict, text = paper.advice(r)
    assert verdict == "WAIT FOR PRICE" and "Persita Tangerang to win at 2.44 or higher (no bookmaker price saved" in text
    five = paper.all_five(r)
    assert "Persita Tangerang to win 2.44 (no price saved)" in five and "Madura" not in five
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
    r = row(p_o25="0.55")                                  # Arsenal .50 / draw .25 / Leeds .25
    dnb = lambda price: next(o for o in paper.options({**r, "more": more(dnb=(price, 2.4))}) if o["name"] == "Arsenal Draw No Bet")
    assert dnb(1.54)["low"] == 1.54 and dnb(1.54)["value"] > 0.0199 > dnb(1.53)["value"]      # .5 * odds + .25 - 1
    assert paper.advice({**r, "more": more(dnb=(1.60, 2.4))})[1].startswith("Arsenal Draw No Bet.")
    five = paper.all_five({**r, "more": more()})
    assert "Arsenal or draw 1.36 (now 1.30)" in five and "Under 3 goals 1.81 (now 1.80)" in five


def test_btts_is_a_bet_only_against_a_pinnacle_price():
    r = row(p_o25="0.55", odds_h="1.5")
    estimate = {**r, "more": json.dumps(paper.parse_more(_event()))}
    assert paper.advice(estimate)[0] != "BET" and "our estimate" in paper.all_five(estimate)
    event = _event(btts_pin=(1.8, 2.05))
    for side, price in zip(event["bookmakers"][1]["markets"][1]["outcomes"], (2.0, 1.8)):
        side["price"] = price
    priced = {**r, "more": json.dumps(paper.parse_more(event))}
    assert paper.advice(priced)[0] == "BET" and paper.advice(priced)[1].startswith("BTTS Yes.")


def test_draw_is_only_mentioned_as_a_bet():
    near = row(odds_h="1.75", odds_a="3.5", odds_d="4.0")       # draw is 2% short, Arsenal and Leeds far off
    assert "Draw" not in paper.advice(near)[1].replace("Draw No Bet", "")
    assert paper.advice({**near, "odds_d": "4.2"})[1].startswith("Draw.")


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
