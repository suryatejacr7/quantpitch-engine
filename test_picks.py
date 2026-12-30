from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import forecast
import paper
import picks

SOON = (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat()


def row(**x):
    return {"kickoff_utc": SOON, "league": "E0", "home": "Arsenal", "away": "Leeds", "flags": "", "event_id": "id1",
            "p_h": "0.65", "p_d": "0.2", "p_a": "0.15", "f_h": "0.65", "f_d": "0.2", "f_a": "0.15",
            "odds_h": "1.55", "odds_d": "4.0", "odds_a": "6.0", **x}


@pytest.fixture
def games():
    """Two seasons of six teams with random scores and prices."""
    rng, rows = np.random.default_rng(3), []
    for week in range(60):
        order = rng.permutation(6)
        for home, away in order.reshape(3, 2):
            now, close = rng.dirichlet([12, 7, 9]), rng.dirichlet([12, 7, 9])
            stats = dict(zip(("hg", "ag", "hst", "ast", "hs", "as_", "hc", "ac"), rng.poisson([1.5, 1.2, 5, 4, 13, 11, 5, 4])))
            rows.append({"league": "E0", "season": "2425" if week < 30 else "2526", "home": f"T{home}", "away": f"T{away}",
                         "date": pd.Timestamp("2025-01-04") + pd.Timedelta(days=7 * week), **stats,
                         **dict(zip(("h", "d", "a"), now)), **dict(zip(("ch", "cd", "ca"), close))})
    return pd.DataFrame(rows).astype({k: float for k in ("hg", "ag")})


def test_forecast_never_uses_a_match_or_anything_after_it(games):
    before = forecast.features(games)
    changed = games.copy()
    changed.loc[90:, ["hg", "ag", "hst", "ast", "hs", "as_", "hc", "ac"]] = 9.0
    pd.testing.assert_frame_equal(before.loc[:92], forecast.features(changed).loc[:92])      # 90 to 92 are one matchday
    assert not before.loc[95:].equals(forecast.features(changed).loc[95:])


def test_upcoming_match_gets_the_same_forecast_as_in_the_test(games, tmp_path, monkeypatch):
    model = forecast.fit(games, forecast.features(games))
    monkeypatch.setattr(forecast, "WEIGHTS", tmp_path / "w.json")
    forecast.WEIGHTS.write_text(__import__("json").dumps(model))
    past, new = games[:-3], games[-3:]
    live = forecast.upcoming(new[["league", "date", "home", "away", "h", "d", "a"]].to_dict("records"), past)
    np.testing.assert_allclose(live, forecast.predict(model, new, forecast.features(games).loc[new.index]))
    np.testing.assert_allclose(live.sum(1), 1)


def test_saved_weights_barely_move_a_match_without_history():
    p = forecast.upcoming([{"league": "TKC", "date": "2026-12-23", "home": "X", "away": "Y", "h": 0.6, "d": 0.22, "a": 0.18}])[0]
    assert np.abs(p - [0.6, 0.22, 0.18]).max() < 0.01


def test_grades_and_lowest_price():
    grade, o = picks.choose(row())
    assert (grade, o["name"], o["low"]) == ("BET", "Arsenal to win", 1.54)
    assert picks.choose(row(odds_h="1.54"))[0] == "BET"
    assert picks.choose(row(odds_h="1.52"))[0] == "LEAN"
    assert picks.choose(row(odds_h="1.50"))[0] == "SKIP"
    assert picks.choose(row(odds_h="2.60"))[0] == "SKIP"        # outside the tested prices, probably a mistake
    assert picks.choose(row(flags="no Pinnacle 1X2", f_h=""))  == ("SKIP", None)


def test_untested_leagues_need_the_wider_margin():
    assert picks.choose(row(league="THA", odds_h="1.55"))[0] == "LEAN"
    grade, o, r, stake = picks.card([row(league="THA", odds_h="1.60")], paper.now(), 2500)[0]
    assert (grade, o["low"], stake) == ("BET", 1.57, 150)


def test_goals_only_when_no_other_type_fits():
    more = '{"book":{"ou":{"3":[2.1,1.8]}},"fair":{"ou":{"3":[0.52,0.48]}}}'
    assert picks.choose(row(more=more))[1]["bet"] == "Win"
    grade, o = picks.choose(row(more=more, odds_h="1.40"))
    assert (grade, o["name"]) == ("BET", "Over 3 goals")
    assert "Exactly 3 goals returns the stake" in picks._checks(row(), o)
    quarter = lambda side: picks._checks(row(), {"bet": "Goals", "market": "ou2.75", "selection": side})
    assert "3 goals wins half" in quarter("O") and "3 goals loses half" in quarter("U")
    assert paper.bet_result("ou2.75", "O", 2, 1) == 0.5 and paper.bet_result("ou2.75", "U", 2, 1) == -0.5
    assert paper.bet_result("ou2.25", "O", 1, 1) == -0.5 and paper.bet_result("ou2.25", "U", 1, 1) == 0.5
    low = lambda side: picks._checks(row(), {"bet": "Goals", "market": "ou2.25", "selection": side})
    assert "2 goals loses half" in low("O") and "2 goals wins half" in low("U")


def test_stakes_follow_the_bankroll_table_without_a_daily_cap():
    assert [picks.bet_stake(b) for b in (1200, 1299, 1300, 1999, 2000, 2500, 3499, 3500)] == [0, 0, 100, 100, 150, 150, 150, 200]
    assert [x[3] for x in picks.card([row(home=f"T{i}") for i in range(6)], paper.now(), 2500)] == [150] * 6


def test_plan_relaxes_the_price_but_never_the_chance():
    what = lambda **x: (p := picks.plan(row(**x))) and (p[0], p[2], p[3])
    assert what(odds_h="1.54") == ("full", 1.54, 1.42)             # 65%: full price 1.54, down to 8% under it
    assert what(odds_h="1.42") == ("small", 1.54, 1.42) and what(odds_h="1.41") == ("low", 1.54, 1.42)
    sixty = dict(p_h="0.6", p_d="0.22", p_a="0.18", f_h="0.6", f_d="0.22", f_a="0.18", odds_d="4.2", odds_a="5.2")
    assert what(**sixty, odds_h="1.59") == ("small", 1.67, 1.59) and what(**sixty, odds_h="1.58")[0] == "low"      # 5% under 65%
    assert what(odds_h="", odds_d="", odds_a="") == ("look", 1.54, 1.42)
    assert what(odds_h="1.95") is None                             # the two bookmakers disagree: news first
    weak = dict(p_h="0.4", p_d="0.28", p_a="0.32", f_h="0.4", f_d="0.28", f_a="0.32")
    assert what(**weak, odds_h="2.3", odds_d="3.3", odds_a="2.9") is None and picks.plan(row(**weak)) is None


def test_plan_leaves_out_bottom_teams_and_likes_a_top_team_at_home_to_one():
    assert picks.plan(row(rank_h="0.8", rank_a="0.9")) is None
    cheap = dict(p_h="0.62", p_d="0.22", p_a="0.16", f_h="0.62", f_d="0.22", f_a="0.16", odds_h="1.45", odds_d="4.4", odds_a="7.0")
    assert picks.plan(row(**cheap))[0] == "low"
    assert picks.plan(row(**cheap, rank_h="0.1", rank_a="0.9"))[0] == "small"
    assert picks.plan(row(**{**cheap, "odds_h": "1.47"}, rank_h="0.1", rank_a="0.9"))[0] == "low"      # only 1.30 to 1.45


def test_table_ranks_teams_by_points_this_season():
    teams = [f"T{i:02}" for i in range(12)]         # the lower number always wins at home and away
    past = pd.DataFrame([{"league": "E0", "season": "2627", "home": h, "away": a, "hg": float(h < a), "ag": float(a < h)}
                         for h in teams for a in teams if h != a])
    slate = [row(home="T00", away="T11"), row(home="T05", away="Unknown"), row(league="THA", home="T00")]
    picks.add_table(slate, past)
    assert (slate[0]["rank_h"], slate[0]["rank_a"]) == (0, 1) and slate[1]["rank_a"] == "" and "rank_h" not in slate[2]
    picks.add_table(new := [row(home="T00", away="T11")], past[:30])
    assert "rank_h" not in new[0]                   # too early in the season


def test_plan_page_shows_stakes_prices_to_look_for_and_live_price():
    at = datetime.now(timezone.utc)
    slate = [row(home="Full"), row(home="Small", odds_h="1.45"), row(home="Cheap", odds_h="1.38"), row(home="Blank", odds_h="", odds_d="", odds_a="")]
    page = picks.text(picks.card(slate, at, 2500), 2500, [], at)
    assert page.index("## Plan") < page.index("## Football first")
    assert "**Full to win** | 65% | - | 1.55 | ₹150 | 1.42 |" in page and "**Small to win** | 65% | - | 1.45 | ₹100 | 1.42 |" in page
    assert "**Blank to win** | 65% | - | 1.54 | 1.42 |" in page and "No Dafabet prices came in" not in page
    assert "- Cheap to win" in page and f"take it from {picks.level_price(.65):.2f}" in page
    assert "No Dafabet prices came in" in picks.text(picks.card(slate[3:], at, 2500), 2500, [], at)
    assert "No stakes" in picks.text(picks.card(slate, at, 1200), 1200, [], at)


def test_nightly_logs_once_writes_the_page_and_settles(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    monkeypatch.setattr(picks.forecast, "history", lambda: None)
    class Football:                 # no downloads: it knows Arsenal and Leeds only
        find = staticmethod(lambda name, code: name if name in ("Arsenal", "Leeds") else None)
        chances = staticmethod(lambda home, away, code: [0.7, 0.2, 0.1])
    monkeypatch.setattr(picks.football, "Model", Football)
    paper.write_slate([row(), row(home="Porto", away="Braga", odds_h="1.52", event_id="id2"),
                       row(league="TKC", home="A", away="B", odds_h="1.52", event_id="id3")])
    picks.nightly(2000), picks.nightly(2000)
    ledger = paper.read_ledger()
    assert [(r["track"], r["home"]) for r in ledger] == [
        ("pick", "Arsenal"), ("lean", "Porto"), ("likely", "Arsenal"), ("likely", "Porto"),
        ("plan", "Arsenal"), ("small", "Porto")]     # paid scores only for bets
    page = (tmp_path / "PICKS.md").read_text(encoding="utf-8")
    assert "Arsenal to win" in page and "₹150" in page and "| Bets | 0 | 0 | - | - | - | 1 |" in page
    assert paper.read_slate()[0]["f_h"] and paper.read_slate()[0]["event_id"] == "id1"
    paper.settle_row(ledger[0], pd.Series({"hg": 2, "ag": 0, "ch": 1.5, "cd": 4.2, "ca": 7.0}))
    assert ledger[0]["status"] == "won" and ledger[0]["clv"]
    capsys.readouterr()
    paper.today(type("A", (), {"bankroll": 2000})())
    out = capsys.readouterr().out           # cell 3 shows the same bet, price and stake
    assert "(1 BET | 2 PLAN | 0 LIKELY | 0 LIVE | 0 SKIP)" in out and "Arsenal to win, not below 1.5" in out and "Suggested stake ₹150" in out
    assert "Kelly" not in out


def test_half_time_prices_only_for_clear_favourites():
    team, h = picks.half_time(row(odds_h="1.50"))
    assert team == "Arsenal" and picks.tier(row(odds_h="1.50")) == "A"
    assert h["level"]["safe"] < h["level"]["win"] < h["behind"]["win"] and 1.8 < h["level"]["win"] < 1.9
    assert picks.half_time(row(p_h="0.15", p_a="0.65", odds_h="6.0", odds_a="1.50"))[0] == "Leeds"
    assert picks.half_time(row(odds_h="2.00", odds_a="3.5")) is None
    assert picks.half_time(row(odds_h="", odds_d="", odds_a=""))[0] == "Arsenal"         # the tier comes from the fair price then


def at_ist(clock, day=26):
    """A kickoff in UTC for a time in India on that day of December 2030."""
    hour, minute = map(int, clock.split(":"))
    return (datetime(2030, 12, day, hour, minute, tzinfo=paper.IST)).astimezone(timezone.utc).isoformat()


def test_kickoff_groups_in_india_time():
    name = lambda clock, day=26: (lambda g: (g[0].day, picks.GROUPS[g[1]][1]))(picks.group({"kickoff_utc": at_ist(clock, day)}))
    assert [name(c) for c in ("06:00", "18:59", "19:00", "22:29", "22:30")] == [(26, g) for g in ("Early", "Early", "Mid", "Mid", "Late")]
    assert name("01:15", 27) == name("05:59", 27) == (26, "Late")      # after midnight still belongs to the evening before


def test_leg_is_the_likeliest_bet_without_a_poor_price():
    name = lambda **x: (lambda o: o and o["name"])(picks.leg(row(home="A", **x)))
    dc = '{"book":{"dc":[%s,1.2,2.4]}}'
    assert name(more=dc % 1.17) == "A or draw" and name(more=dc % 1.16) == "A to win"       # nothing under 1.17
    assert name(odds_h="1.49") == "A to win" and name(odds_h="1.40") is None                 # 0.65 x 1.40 is under 0.96
    goals = '{"book":{"ou":{"3":[1.25,3.8]}},"fair":{"ou":{"3":[0.8,0.2]}}}'
    assert name(more=goals) == "A to win" and name(odds_h="1.40", more=goals) == "Over 3 goals"


def at_ist_time(clock):
    return paper.iso(at_ist(clock))


def test_tickets_have_three_legs_at_most_and_one_block_for_each_group():
    slate = [row(home=f"T{i}", odds_h=str(1.5 + i / 100), kickoff_utc=at_ist("20:00")) for i in range(5)]
    slate += [row(home="Early", kickoff_utc=at_ist("15:00")), row(home="Past", kickoff_utc="2026-01-01T00:00:00+00:00")]
    found = picks.likely(slate, paper.now())
    assert [r["home"] for _, r in found] == ["Early", "T0", "T1", "T2"] and picks.LEGS == 3
    page = "\n".join(picks.tickets_text(found, lambda r: r["home"], 50))
    early, mid = page.split("### ")[1:]
    assert early.startswith("Early games") and "**Single, leg 1 (our pick):**" in early and "Double" not in early
    assert "pays 2.27, ₹50 returns about ₹113. Wins about 42 times in 100" in mid
    assert mid.index("Single, leg 1 (our pick)") < mid.index("Double, legs 1 + 2 (extra, the only one today)") < mid.index("Treble, all three (fun money only)")
    assert "T3" not in page and "none, the bankroll is at its floor" in "\n".join(picks.tickets_text(found, lambda r: "", 0))
    everything = picks.text(picks.card(slate, paper.now()), 2000, [], paper.now(), found)
    assert everything.index("## Tickets to place") < everything.index("## Bets where") and "Bet at" not in everything
    assert everything.count("**Also in a ticket above:**") == 1 and "### 1. T4 to win" in everything
    message = picks.phone(picks.card(slate, at_ist_time("12:00")), at_ist_time("12:00"))
    assert "Early to win (Early v Leeds): now 1.55" in message and "PARLAY Mid: T4 to win + T1 to win, not below 2.02" in message


def test_one_double_a_day_from_the_likeliest_group():
    legs = lambda clock, p: [({"p": x}, row(kickoff_utc=at_ist(clock))) for x in p]
    found = legs("15:00", [0.7, 0.6]) + legs("20:00", [0.8, 0.7]) + legs("23:30", [0.9])
    day = picks.group(found[0][1])[0]
    assert picks.best_doubles(found) == {day: 1} and picks.best_doubles(found[4:]) == {}


def test_bet_of_the_day_is_the_likeliest_leg_from_75_percent():
    legs = lambda clock, p, **x: [({"p": q, "bet": "Win", "name": f"T{q}", "price": 1.3}, row(kickoff_utc=at_ist(clock), **x)) for q in p]
    found = legs("15:00", [0.76, 0.6]) + legs("20:00", [0.8, 0.7], league="TKC")
    day = picks.group(found[0][1])[0]
    assert picks.best_bets(found)[day][0]["p"] == 0.8 and picks.best_bets(legs("15:00", [0.74])) == {}
    page = "\n".join(picks.best_text(found, lambda r: "", lambda r: ""))
    assert "T0.8** at 1.30" in page and "often rest players" in page and "doesn't cover this competition" in page
    assert "none.** No bet reaches 75%" in "\n".join(picks.best_text(legs("15:00", [0.74]), lambda r: "", lambda r: "")) and picks.best_text([], str, str) == []
    logged = [{"track": "likely", "model_p": str(o["p"]), "kickoff_utc": r["kickoff_utc"]} for o, r in found]
    assert [r["model_p"] for r in picks.best_logged(logged)] == ["0.8"]


def test_football_first_shows_no_price_and_warns_on_a_big_gap():
    slate = [row(own_h="0.70", own_d="0.2", own_a="0.10"), row(home="Hull", away="Stoke", own_h="0.30", own_d="0.2", own_a="0.50"),
             row(home="Even", own_h="0.36", own_d="0.3", own_a="0.34"), row(home="Unknown")]
    page = "\n".join(picks.football_text(slate, paper.now(), lambda r: r["home"], lambda r: "tonight"))
    assert page.index("| **Arsenal** | Arsenal | tonight | 70% | Strong |") < page.index("| **Stoke** | Hull | tonight | 50% | Check first |")
    assert "Warning, Stoke" in page and "Warning, Arsenal" not in page and "Even" not in page and "Unknown" not in page and "1.55" not in page
    assert picks.own_chance(slate[0], {"bet": "Draw No Bet", "selection": "H"}) == pytest.approx(0.875)
    assert picks.own_chance(slate[0], {"bet": "Double Chance", "selection": "X2"}) == pytest.approx(0.3)
    assert picks.own_chance(slate[0], {"bet": "BTTS", "selection": "Y"}) is None


def test_a_broken_football_model_does_not_stop_the_picks(monkeypatch, tmp_path):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paper, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(picks.forecast, "history", lambda: None)
    def broken():
        raise OSError("no connection")
    monkeypatch.setattr(picks.football, "Model", broken)
    paper.write_slate([row()])
    picks.nightly(2000)
    assert "## Tickets to place" in (tmp_path / "PICKS.md").read_text(encoding="utf-8")


def test_favourites_under_1_17_wait_on_the_live_list():
    strong = {"p_h": "0.85", "p_d": "0.1", "p_a": "0.05", "f_h": "0.85", "f_d": "0.1", "f_a": "0.05", "odds_d": "7.5", "odds_a": "15"}
    r = row(odds_h="1.16", more='{"book":{"ou":{"3":[1.25,3.8]}},"fair":{"ou":{"3":[0.8,0.2]}}}', **strong)
    assert picks.leg(r) is None and picks.leg(row(odds_h="1.17", **strong))["name"] == "Arsenal to win"
    p = picks.live_prices(r)
    assert p["team"] == "Arsenal" and picks.LEG_PRICE <= p["safe"] < p["behind"] and 1.17 < p["level"] < p["half"] < p["behind"]
    away = {**row(odds_h="15", odds_d="7.5", odds_a="1.16"), **{a: strong[b] for a, b in (("p_h", "p_a"), ("p_d", "p_d"), ("p_a", "p_h"))}}
    assert picks.live_prices(away)["team"] == "Leeds" and picks.live_prices(row(odds_h="1.17", **strong)) is None
    page = picks.text(picks.card([r], paper.now()), 2000, [], paper.now())
    assert "Keep for live: favourites under 1.17 (1)" in page and "Leave these" not in page and "watch at half-time" not in page
    assert picks.advice(r)[0] == "LIVE"


def test_a_leg_may_drop_a_little_before_it_is_left_out():
    o = picks.leg(row())
    assert picks.still_fine(o) == 1.45                         # 0.65 x 1.45 is just over 0.94
    dnb = next(o for o in picks.options(row(more='{"book":{"dnb":[1.30,4]}}', f_h="0.6", f_d="0.2", f_a="0.2")) if o["bet"] == "Draw No Bet")
    assert 0.2 + 0.8 * dnb["p"] * picks.still_fine(dnb) == pytest.approx(0.94, abs=0.006)


def test_parlays_on_paper():
    leg = lambda p, status, pnl, clock="20:00": {"track": "likely", "kickoff_utc": at_ist(clock), "model_p": p, "ev": 0, "status": status, "pnl": pnl, "odds": 1.5}
    won = [leg(.8, "won", .3), leg(.7, "won", .5)]
    assert picks.parlays(won + [leg(.66, "lost", -1), leg(.9, "lost", -1, "23:00")], 2) == [(pytest.approx(0.95), 2.25)]
    assert picks.parlays(won + [leg(.66, "lost", -1)], 3) == [(-1, 1.5 ** 3)] and picks.parlays(won, 3) == []
    assert picks.parlays([won[0], leg(.7, "open", "")], 2) == []


def test_results_show_win_rate_next_to_profit():
    leg = lambda i, track, p, status, pnl: {"track": track, "league": "E0", "event_id": i, "market": "1x2", "selection": "H", "ev": 0, "odds": 1.25,
                                            "kickoff_utc": f"2026-12-2{i}T12:00:00+00:00", "model_p": p, "status": status, "pnl": pnl}
    page = picks.results([leg(1, "pick", .81, "won", .25), leg(1, "likely", .81, "won", .25), leg(2, "likely", .82, "lost", -1),
                          leg(3, "likely", .7, "push", 0), leg(4, "likely", .7, "open", "")])
    assert "| Bets | 1 | 1 | 100% | 80% | +25.0 | 0 |" in page
    assert "| Ticket legs as singles | 3 | 1 | 50% | 80% | -25.0 | 1 |" in page
    assert "| 80%+ picks | 2 | 1 | 50% | 80% | -37.5 | 0 |" in page        # the same bet in both lists counts once
    assert picks._mark({"p": .8}) and not picks._mark({"p": .79})


def test_no_bet_when_the_two_bookmakers_disagree_strongly():
    goals = lambda over, under: row(odds_h="1.15", odds_d="7.5", odds_a="15", p_h="0.85", p_d="0.1", p_a="0.05", f_h="0.85", f_d="0.1", f_a="0.05",
                                    more='{"book":{"ou":{"3.75":[%s,%s]}},"fair":{"ou":{"3.75":[0.6355,0.3645]}}}' % (over, under))
    grade, o = picks.choose(goals(1.76, 2.07))
    assert grade == "SKIP" and o["name"] == "Over 3.75 goals" and 0.09 < o["gap"] < 0.10
    page = picks.text([(grade, o, goals(1.76, 2.07), 0)], 2000, [], paper.now())
    assert "Keep for live" in page and "disagree on another bet" in page
    assert "disagree by 9 points" in picks.why_not(o)
    assert picks.choose(goals(1.70, 2.25))[0] == "BET"          # about 5 points apart
    assert picks.likely([goals(1.76, 2.07)], paper.now()) == []
    assert picks.choose(row(odds_h="2.10", odds_d="3.4", odds_a="3.5"))[0] == "SKIP"
    assert picks.choose(row())[1]["gap"] < 0.05

def test_the_bankroll_comes_from_the_private_ledger(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    assert paper.bankroll() == paper.EXAMPLE_BANKROLL and "No bankroll saved" in capsys.readouterr().out
    (tmp_path / "bankroll.txt").write_text("4,250\n")
    assert paper.bankroll() == 4250 and paper.bankroll(500) == 500 and not capsys.readouterr().out


def handicap_row(ah, **book):
    """Lamphun v Ratchaburi as Dafabet showed it on 24 Dec 2026."""
    fair = {"p_h": "0.27", "p_d": "0.25", "p_a": "0.48", "f_h": "0.27", "f_d": "0.25", "f_a": "0.48"}
    return row(**fair, odds_h="3.5", odds_d="3.75", odds_a="1.93", more=__import__("json").dumps({"book": {"dc": [1.73, 1.25, 1.27], "ah": ah, **book}}))


def test_the_same_bet_as_a_handicap_is_used_when_it_pays_more():
    r = handicap_row({"0.5": [1.93, 1.92]})
    by = {(o["market"], o["selection"]): o for o in picks.options(r)}
    home = by["dc", "1X"]
    assert (home["price"], home["slip"], home["usual"]) == (1.93, "+0.5", 1.73)
    assert "Asian Handicap +0.5 on Arsenal" in picks._checks(r, home) and "1.93 instead of 1.73 as Double Chance" in picks._checks(r, home)
    assert by["1x2", "A"]["price"] == 1.93 and "slip" not in by["1x2", "A"]        # -0.5 pays 1.92, less than the win
    assert by["dc", "X2"]["price"] == 1.27 and "slip" not in by["dc", "X2"]


def test_each_side_reads_its_own_handicap_line():
    r = handicap_row({"-0.5": [3.6, 1.32], "0": [2.7, 1.5], "0.5": [1.9, 1.99]}, dnb=[2.65, 1.47])
    got = {(o["market"], o["selection"]): (o["price"], o.get("slip")) for o in picks.options(r)}
    assert got["1x2", "H"] == (3.6, "-0.5") and got["dc", "X2"] == (1.32, "+0.5")
    assert got["dnb", "H"] == (2.7, "0") and got["dnb", "A"] == (1.5, "0")
    assert got["dc", "1X"] == (1.9, "+0.5") and got["1x2", "A"] == (1.99, "-0.5")


def test_a_handicap_price_that_does_not_fit_the_match_is_ignored():
    wrong = {(o["market"], o["selection"]): o for o in picks.options(handicap_row({"0.5": [2.6, 1.5]}))}
    assert wrong["dc", "1X"]["price"] == 1.73 and wrong["1x2", "A"]["price"] == 1.93


def test_full_list_shows_every_fitting_match_and_says_why_the_others_are_out():
    at = datetime.now(timezone.utc)
    good = [row(home=f"T{i}", event_id=f"id{i}") for i in range(5)]
    out = [row(home="Short", odds_h="1.10", p_h="0.88", p_d="0.08", p_a="0.04", f_h="0.88", f_d="0.08", f_a="0.04", odds_d="9.0", odds_a="19.0"),
           row(home="Unpriced", odds_h="", odds_d="", odds_a=""),
           row(home="Even", p_h="0.37", p_d="0.28", p_a="0.35", f_h="0.37", f_d="0.28", f_a="0.35", odds_h="2.6", odds_d="3.3", odds_a="2.7"),
           row(home="Dear", odds_h="1.42"), row(home="Odd", odds_h="1.95")]
    slate = good + out
    assert len(picks.likely(slate, at)) == 3
    assert all(picks.leg(r) in picks.fitting(r) for r in good) and not any(picks.fitting(r) for r in out)
    page = picks.text(picks.card(slate, at, 3000), 3000, [], at, picks.likely(slate, at))
    assert "fits (5 of 10 checked)" in page and "Left out, and why (5)" in page
    left = page.split("## Left out, and why")[1]
    for home, why in (("Short", "is under 1.17, only for live"), ("Unpriced", "no Dafabet price saved"), ("Even", "no bet with a saved price reaches 60%"),
                      ("Dear", "prices are poor. Closest: Dear to win at 1.42"), ("Odd", "check the news first")):
        assert any(line.startswith(f"- {home} v") and why in line for line in left.splitlines()), home


def test_full_list_names_each_bet_type_once():
    r = row(more='{"book": {"dnb": [1.3, 3.4], "dc": [1.2, 1.4, 2.6]}}')
    assert [o["bet"] for o in picks.fitting(r)] == ["Win", "Draw No Bet", "Double Chance"]


def test_full_list_marks_a_btts_chance_that_is_our_estimate():
    chances = {"p_h": "0.45", "p_d": "0.25", "p_a": "0.3", "f_h": "0.45", "f_d": "0.25", "f_a": "0.3", "odds_h": "2.1", "odds_a": "3.1"}
    r = row(p_o25="0.62", more='{"book": {"btts": [1.6, 2.2]}}', **chances)
    assert [(o["name"], o["tested"]) for o in picks.fitting(r)] == [("BTTS Yes", False)] and picks.leg(r) is None
    assert "BTTS Yes 65% (our estimate) at 1.60" in "\n".join(picks.full_text([r], lambda r: "x", lambda r: "y"))
