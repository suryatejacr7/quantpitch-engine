from datetime import timedelta

import pytest

import paper
import scoreboard as sb


class FakeModel:
    find = staticmethod(lambda name, code: {"Al Nassr": "1", "Al Hilal": "2"}.get(name))
    chances = staticmethod(lambda h, a, code: [0.5, 0.2, 0.3])


def ist(hours):
    return (paper.now().astimezone(paper.IST) + timedelta(hours=hours)).strftime(sb.TIME)


def call(who="surya", bet="home", start=5, **x):
    return {"made_ist": ist(0), "who": who, "league": "KSA", "kickoff_ist": ist(start), "home": "Al Nassr", "away": "Al Hilal", "bet": bet, **x}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)


def test_a_call_brings_in_the_models_own_once():
    rows = sb.add([], call(tags="good form", why="scores every match"), FakeModel)
    assert [(r["who"], r["bet"]) for r in rows] == [("surya", "home"), ("model", "home")] and rows[1]["chance"] == "0.500"
    rows = sb.add(rows, call("claude", "btts"), FakeModel)
    assert [r["who"] for r in rows] == ["surya", "model", "claude"]
    sb.write(rows)
    assert sb.read() == rows


def test_late_double_and_unknown_calls_are_refused():
    for bad in (call(start=-3), call(start=-1), call(who="gemini"), call(bet="corners"), call(start=-1, minute="60", score="x")):
        with pytest.raises(ValueError):
            sb.add([], bad)
    rows = sb.add([], call(start=-1, minute="30", score="0-1"), FakeModel)
    assert len(rows) == 1                               # a live call has no model call next to it
    with pytest.raises(ValueError):
        sb.add(rows, call(start=-1, minute="40", score="0-1"))


def test_scores_come_from_espn_and_every_call_is_graded(monkeypatch):
    rows = []
    for who, bet in (("surya", "home"), ("claude", "home-dnb"), ("model", "away")):
        rows.append({**dict.fromkeys(sb.FIELDS, ""), **call(who, bet, start=-4)})
    sb.write(rows)
    day = paper.iso(paper.now().isoformat()) - timedelta(hours=4)
    monkeypatch.setattr(sb.football, "results", lambda since: [{"date": day.strftime("%Y-%m-%dT%H:%MZ"), "home": {"id": "1"}, "away": {"id": "2"}, "hg": 1, "ag": 1}])
    assert [(r["ft"], r["result"]) for r in sb.nightly(FakeModel)] == [("1-1", "lost"), ("1-1", "returned"), ("1-1", "lost")]
    assert sb.read()[1]["result"] == "returned"


def test_report_compares_the_same_matches_and_counts_reasons():
    done = lambda who, bet, ft, **x: {**dict.fromkeys(sb.FIELDS, ""), **call(who, bet, start=-4), "ft": ft, **x}
    rows = [done("surya", "home", "2-0", price="1.80", tags="good form, stronger team"), done("claude", "btts", "2-0", price="1.70"), done("model", "home", "2-0"),
            done("surya", "home-dc", "0-1", minute="30", score="0-1", tags="good form")]
    for r in rows:
        r["result"] = sb.grade(r)
    text = "\n".join(sb.report(rows))
    assert "| Surya, before kickoff | 1 | 1 | 100% | +80 (1 with a price) | 0 |" in text
    assert "| Claude, before kickoff | 1 | 0 | 0% | -100 (1 with a price) | 0 |" in text
    assert "| Surya, live | 1 | 0 | 0% | - | 0 |" in text and "On the 1 finished matches all three called" in text
    assert "| good form | 2 | 1 | 50% |" in text and "| stronger team | 1 | 1 |" in text
    assert sb.report([]) == []


def test_half_results():
    assert sb.grade({"bet": "over-2.25", "ft": "1-1"}) == "half lost" and sb.grade({"bet": "over-1.75", "ft": "1-1"}) == "half won"


def test_goal_line_typed_without_the_dash():
    assert [sb.grade({"bet": "under2", "ft": ft}) for ft in ("0-1", "1-1", "2-1")] == ["won", "returned", "lost"]
