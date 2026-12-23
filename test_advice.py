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
    verdict, text = paper.advice(row(home="Madura United", away="Persita Tangerang", p_h="0.3185", p_d="0.2634",
                                     p_a="0.4181", odds_h="", odds_d="", odds_a="", p_o25="0.5399"))
    assert verdict == "WAIT FOR PRICE"
    assert "Persita Tangerang to win at 2.44 or higher (no bookmaker price saved" in text
    assert "Over 2.5 goals at 1.89 or higher" in text and "Madura United to win" not in text


def test_slate_row_marks_markets_without_pinnacle():
    m = {"sel": ["H", "D", "A"], "ref": None, "cons": [.5, .25, .25], "best": [2, 3, 3], "book": [""] * 3}
    r = paper._build_slate_row("E0", paper.now(), "A", "B", None, {"1x2": m}, {})
    assert "no Pinnacle 1X2" in r["flags"] and "no Pinnacle O2.5" in r["flags"]


def test_live_results_explain_small_samples(capsys):
    stats = defaultdict(dict, {"EARLY_PUSH": {"WIN": 13, "PUSH": 9, "LOSS": 2, "SCORED": 21}})
    settle_live.explain(stats)
    out = capsys.readouterr().out
    assert "13 of 15 won live. Too few to trust. Longer test: 58% of 416." in out
