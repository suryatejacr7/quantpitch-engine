"""Offline tests: python test_paperbook.py"""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

import paper
import radar
from core import DixonColes, devig, ev, kelly, probs
from paper import parse_event, settle_row, team_mapper

def synthetic(seed=0, rounds=12):
    rng, rows, day = np.random.default_rng(seed), [], pd.Timestamp("2024-08-01")
    strength = {f"T{i}": (i - 5) * 0.08 for i in range(10)}
    for _ in range(rounds):
        for h in strength:
            for a in strength:
                if h != a and rng.random() < 0.25:
                    hg = rng.poisson(np.exp(0.35 + strength[h] - strength[a]))
                    ag = rng.poisson(np.exp(0.1 + strength[a] - strength[h]))
                    rows.append(("X", day, h, a, hg, ag, np.nan, np.nan))
        day += pd.Timedelta(days=14)
    return pd.DataFrame(rows, columns=["league", "date", "home", "away", "hg", "ag", "hst", "ast"])

class Tests(unittest.TestCase):
    def test_probs_sum(self):
        p = probs(3.5, 2.0, -0.06)
        self.assertAlmostEqual(p["H"] + p["D"] + p["A"], 1)
        self.assertAlmostEqual(p["O"] + p["U"], 1)

    def test_devig(self):
        self.assertAlmostEqual(devig([2.1, 3.4, 3.6]).sum(), 1, places=6)
        self.assertIsNone(devig([1.0, 3.0]))

    def test_dnb_push(self):
        # win 50%, draw 25%, loss 25% at 1.60: 0.5*0.6 - 0.25
        self.assertAlmostEqual(ev(0.5, 1.6, p_push=0.25), 0.05)
        self.assertEqual(kelly(0.3, 2.0), 0)

    def test_model_ranks_strength(self):
        d = synthetic()
        m = DixonColes().fit(d, pd.Timestamp("2025-03-01"))
        self.assertGreater(m.predict("T9", "T0")["H"], m.predict("T0", "T9")["H"])

    def test_no_future_leak(self):
        d, cut = synthetic(), pd.Timestamp("2024-11-01")
        changed = d.copy()
        changed.loc[changed.date >= cut, ["hg", "ag"]] = 9
        a = DixonColes().fit(d, cut).predict("T1", "T2")
        b = DixonColes().fit(changed, cut).predict("T1", "T2")
        self.assertEqual(a, b)

    def test_names_never_fuzzy(self):
        f = team_mapper({"Man City", "Man United", "Arsenal"})
        self.assertEqual(f("Manchester United"), "Man United")
        self.assertEqual(f("Arsenal FC"), "Arsenal")
        self.assertIsNone(f("Manchester"))
        self.assertIsNone(f("Liverpool"))

    def test_parse_and_settle(self):
        def bm(key, h, d, a):
            return {"key": key, "markets": [{"key": "h2h", "outcomes": [
                {"name": "A", "price": h}, {"name": "Draw", "price": d}, {"name": "B", "price": a}]}]}
        m = parse_event({"home_team": "A", "away_team": "B",
                         "bookmakers": [bm("pinnacle", 2.0, 3.5, 4.0), bm("x", 2.2, 3.3, 3.8)]})["1x2"]
        self.assertEqual(m["best"], [2.2, 3.3, 3.8])   # pinnacle is reference only
        self.assertIsNotNone(m["ref"])
        r = {"selection": "H", "market": "1x2", "odds": "2.2", "units": "1", "clv": ""}
        settle_row(r, NS(hg=2, ag=0, ch=2.0, cd=3.5, ca=4.0, co=None, cu=None))
        self.assertEqual((r["status"], r["pnl"]), ("won", 1.2))
        self.assertGreater(r["clv"], 0)

def event(eid, home="Home FC", away="Away FC", score=(0, 1), minute=60):
    return {"id": eid, "date": "2026-12-13T14:00Z", "status": {"displayClock": f"{minute}'", "type": {"state": "in"}},
            "competitions": [{"competitors": [  # away listed first on purpose
                {"homeAway": "away", "score": str(score[1]), "team": {"id": "2", "displayName": away}},
                {"homeAway": "home", "score": str(score[0]), "team": {"id": "1", "displayName": home}}]}]}

def summary(home=(60, 7, 14, 8, 0), away=(40, 1, 4, 1, 0)):
    names = ("possessionPct", "shotsOnTarget", "totalShots", "wonCorners", "redCards")
    block = lambda tid, v: {"team": {"id": tid}, "statistics": [{"name": n, "displayValue": str(x)}
                                                               for n, x in zip(names, v)]}
    return {"boxscore": {"teams": [block("2", away), block("1", home)]}}

RATINGS = {"E0": {"teams": ["Arsenal", "Fulham"], "p": [0.5, -0.2, 0.3, -0.1, 0, 0, 0.1, 0.25],
                  "current": ["Arsenal", "Fulham"], "rho": -0.05, "recent": {}}}

class TempData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = paper.DATA_DIR, paper.LEDGER
        paper.DATA_DIR = Path(self.tmp.name)
        paper.LEDGER = paper.DATA_DIR / "ledger.csv"

    def tearDown(self):
        paper.DATA_DIR, paper.LEDGER = self.old
        self.tmp.cleanup()

class RadarTests(TempData):
    def test_parallel_fetch_and_team_ids(self):
        threads = set()
        def get(url, params=None):
            threads.add(threading.get_ident())
            time.sleep(0.2)
            if url.endswith("scoreboard"):
                return {"events": [event("10"), event("11", minute=80)]} if "eng.1" in url else {"events": []}
            return summary()
        start = time.perf_counter()
        matches, live, problems = radar.scan(["E0", "D1", "SP1", "I1", "F1", "E1", "D2", "N1"], get=get)
        self.assertLess(time.perf_counter() - start, 1.0)   # 1.8s if run one by one
        self.assertGreater(len(threads), 1)
        self.assertEqual((live, len(matches), problems), (2, 1, []))
        m = matches[0]
        self.assertEqual((m["home"]["name"], m["home"]["sot"], m["away"]["goals"]), ("Home FC", 7, 1))

    def test_failed_scoreboard_is_reported(self):
        self.assertEqual(radar.scan(["E0"], get=lambda u, p=None: None)[2], ["E0: scoreboard failed"])

    def test_dominant_favourite_needs_cache(self):
        m = radar.parse_live("E0", event("1", "Arsenal", "Fulham"), summary())
        self.assertIn("DOMINANT_FAVORITE", [a["type"] for a in radar.evaluate(m, RATINGS)])
        self.assertIn("TRAILING_PRESSURE", [a["type"] for a in radar.evaluate(m, {})])
        m["minute"] = 76
        self.assertEqual(radar.evaluate(m, RATINGS), [])

    def test_sterile_possession(self):
        m = radar.parse_live("E0", event("1"), summary(home=(70, 1, 9, 2, 0), away=(30, 1, 3, 1, 0)))
        self.assertEqual([a["target"] for a in radar.evaluate(m, {})], ["SKIP"])

    def test_ratings_cache_roundtrip(self):
        model = DixonColes().fit(synthetic(), pd.Timestamp("2025-03-01"))
        paper.save_ratings({"X": model.to_dict()})
        paper.save_ratings({"Y": model.to_dict()})   # merge, not overwrite
        cache = paper.load_ratings()
        self.assertEqual(sorted(cache), ["X", "Y"])
        self.assertEqual(len(cache["X"]["p"]), 3 * len(cache["X"]["teams"]) + 2)
        (paper.DATA_DIR / "ratings_cache.json").write_text("{broken")
        self.assertEqual(paper.load_ratings(), {})

    def test_live_alert_dedup(self):
        m = radar.parse_live("E0", event("1", "Arsenal", "Fulham"), summary())
        first = radar.evaluate(m, RATINGS)
        self.assertEqual(radar.log_alerts(first), len(first))
        again = radar.evaluate(m, RATINGS)
        self.assertEqual(radar.log_alerts(again), 0)
        self.assertEqual(len(radar.read_alerts()), len(first))
        self.assertEqual([a["alert_id"] for a in first], [a["alert_id"] for a in again])

    def test_log_live_and_settle(self):
        m = radar.parse_live("E0", event("1", "Arsenal", "Fulham"), summary())
        found = radar.evaluate(m, RATINGS)
        radar.log_alerts(found)
        args = NS(mark=None, result=None, id=found[0]["alert_id"], odds=2.0, market="next", score=None)
        radar.log_live(args)
        radar.log_live(args)     # duplicate ignored
        rows = paper.read_ledger()
        self.assertEqual(len(rows), 1)
        r = dict(rows[0])                                   # home side, score 0-1
        self.assertTrue(paper.settle_live(dict(r), 1, 1))
        self.assertFalse(paper.settle_live(dict(r), 1, 2))  # both scored later: order unknown
        lost = dict(r); paper.settle_live(lost, 0, 1)
        self.assertEqual(lost["status"], "lost")
        push = dict(r, market="live_dnb"); paper.settle_live(push, 1, 1)
        self.assertEqual((push["status"], push["pnl"]), ("push", 0.0))
        won = dict(r, market="live_over", selection="1.5"); paper.settle_live(won, 1, 1)
        self.assertEqual(paper.live_summary([won, lost, push])["hit_rate"], 0.5)

class PriceTests(unittest.TestCase):
    def test_min_odds_give_target_ev(self):
        o = paper.min_odds([0.5, 0.3, 0.2])
        self.assertAlmostEqual(ev(0.5, o["H"]), 0.03)
        self.assertAlmostEqual(ev(0.5, o["Home DNB"], p_push=0.3), 0.03)
        self.assertAlmostEqual(ev(0.8, o["1X"]), 0.03)

if __name__ == "__main__":
    unittest.main()
