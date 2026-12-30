import base64
import json
import urllib.error

import pytest

import paper
import picks
import sync
import typed
from test_picks import row

NO = dict(odds_h="", odds_d="", odds_a="")


def slate():
    return [row(**NO), row(home="Man United", away="Sunderland", **NO), row(league="AUS", home="Perth", away="Melbourne City FC", **NO),
            row(league="AUSW", home="Perth W", away="Melbourne City FC", **NO), row(home="Aston Villa", away="Liverpool", **NO)]


def test_typed_prices_reach_the_plan():
    s = slate()
    assert typed.prices("Arsenal 1.55, man utd dnb 1.25; Villa btts 1.50\nMelbourne City women or draw 1.9, leeds over 2.5 1.8", s) == []
    assert s[0]["odds_h"] == "1.55" and s[0]["odds_o25"] == "1.8" and picks.plan(s[0])[0] == "full"
    assert json.loads(s[1]["more"])["book"]["dnb"] == [1.25, 0] and json.loads(s[4]["more"])["book"]["btts"] == [1.5, 0]
    assert json.loads(s[3]["more"])["book"]["dc"] == [0, 0, 1.9] and not s[2].get("more")


def test_what_cannot_be_read_is_named_and_a_typing_error_is_no_bet():
    s = slate()
    problems = typed.prices("Real Madrid 1.5, Arsenal, Perth 1.4", s)
    assert len(problems) == 2 and "Real Madrid" in problems[0] and "no price" in problems[1] and s[2]["odds_h"] == "1.4"
    typed.prices("Arsenal 2.55", s)             # 65% against a price that says 39%
    assert picks.plan(s[0]) is None and "disagree" in picks.dropped(s[0])


def test_typed_prices_replace_old_ones_of_the_same_match():
    r = row(flags=f"mkt-only | {paper.OLD_PRICE} 2026-12-29T22:11+00:00")
    assert picks.old_price(r).hour == 22
    typed.prices("Arsenal 1.45", [r])
    assert r["odds_h"] == "1.45" and r["odds_d"] == "" and r["flags"] == "mkt-only | typed" and picks.old_price(r) is None


def test_old_prices_are_shown_but_never_logged():
    r = row(flags=f"{paper.OLD_PRICE} 2026-12-29T22:11+00:00")
    rows = picks.card([r], paper.now(), 2500)
    assert picks.log(rows, [], paper.now()) == [] and "prices here are old" in picks.text(rows, 2500, [], paper.now(), detail=False)


@pytest.mark.parametrize("line, want", [
    ("Arsenal win 1.55 150 won", ("single", "Arsenal to win", "1.55", "150", "won", "82.5")),
    ("Arsenal + man united 2.40 100 lost", ("double", "Arsenal to win + Man United to win", "2.40", "100", "lost", "-100")),
    ("villa btts 1.50 100 cashout 135", ("single", "BTTS Yes", "1.50", "100", "cashed out", "35")),
    ("live Arsenal dnb 1.66 \u20b91,411 won", ("live single", "Arsenal Draw No Bet", "1.66", "1411", "won", "931.26")),
    ("Leeds over 2.5 1.72 rs 100 refund", ("single", "Over 2.5 goals", "1.72", "100", "returned", "0")),
    ("Al Hussein @1.40 300", ("single", "Al Hussein", "1.40", "300", "", ""))])
def test_bets_in_plain_words(line, want):
    b = typed.bet(line, slate())
    assert (b["kind"], b["bet"], b["price"], b["stake_inr"], b["result"], b["profit_inr"]) == want


def test_a_bet_without_price_or_stake_is_refused():
    for line in ("Arsenal win 150", "Arsenal 1.5", "Arsenal 1.5 150 20"):
        with pytest.raises(ValueError):
            typed.bet(line, slate())


def test_the_same_bet_again_only_fills_in_the_result():
    first, later = typed.bet("Arsenal 1.55 150", slate()), typed.bet("Arsenal 1.55 150 won", slate())
    rows, said = typed.add([], [first])
    rows, said = typed.add(rows, [later])
    assert len(rows) == 1 and rows[0]["result"] == "won" and said[0][0] == "result added"
    assert typed.add(rows, [later])[1][0][0] == "already saved"
    assert typed.read_bets(typed.bets_text(rows)) == rows


def test_edit_saves_on_github_and_says_when_the_token_may_not(monkeypatch):
    monkeypatch.setenv("GITHUB_PAT", "x")
    monkeypatch.setattr(sync, "_ledger", lambda path: json.dumps({"sha": "1", "content": base64.b64encode(b"old").decode()}).encode())
    sent = []
    class Answer:
        __enter__ = lambda self: self
        __exit__ = lambda *a: None
    monkeypatch.setattr(sync.urllib.request, "urlopen", lambda req, timeout: sent.append(json.loads(req.data)) or Answer())
    assert sync.edit("bets.csv", lambda old: old + " new", "m") == "" and base64.b64decode(sent[0]["content"]) == b"old new" and sent[0]["sha"] == "1"
    def refuse(req, timeout):
        raise urllib.error.HTTPError("u", 403, "no", {}, None)
    monkeypatch.setattr(sync.urllib.request, "urlopen", refuse)
    assert "Read and write" in sync.edit("bets.csv", lambda old: old + " new", "m")
