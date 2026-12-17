import csv, json, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

APP = Path(__file__).resolve().parent
ALERTS_FILE = APP / "board_alerts.csv"
SETTLED_FILE = APP / "board_alerts_settled.csv"

SLUG_MAP = {
    "E0": "eng.1", "E1": "eng.2", "SP1": "esp.1", "I1": "ita.1",
    "D1": "ger.1", "D2": "ger.2", "F1": "fra.1", "N1": "ned.1",
    "P1": "por.1", "T1": "tur.1", "B1": "bel.1", "SC0": "sco.1",
    "UCL": "uefa.champions", "UEL": "uefa.europa", "UECL": "uefa.europa.conf",
    "MLS": "usa.1", "JPN": "jpn.1", "AUS": "aus.1",
}
try:
    from core import LEAGUES as _CORE_LEAGUES
    for _code, (_, _slug) in _CORE_LEAGUES.items():
        SLUG_MAP[_code] = _slug
except Exception:
    pass

SETTLED_FIELDS = [
    "logged_at_ist", "match_id", "league", "minute", "home", "away",
    "alert_score", "ft_score", "press_h", "press_a", "press_per_min_h", "press_per_min_a",
    "signal_key", "primary_market", "outcome", "scored_after",
]

def fetch_final_score(item):
    match_id, lg = item
    slug = SLUG_MAP.get(lg)
    if not slug or not match_id:
        return match_id, None
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={match_id}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8"))
        comp = data.get("header", {}).get("competitions", [{}])[0]
        st_name = comp.get("status", {}).get("type", {}).get("name", "")
        if st_name not in ("STATUS_FULL_TIME", "STATUS_FINAL"):
            return match_id, None
        scores = {}
        for c in comp.get("competitors", []):
            scores[c.get("homeAway")] = int(c.get("score") or 0)
        if "home" in scores and "away" in scores:
            return match_id, (scores["home"], scores["away"])
    except Exception:
        pass
    return match_id, None

def grade_alert(row, ft_h, ft_a):
    sc_h, sc_a = int(row["score_h"]), int(row["score_a"])
    sig_key = row["signal_key"]
    sig_type = sig_key.split(" -> ")[0].strip()

    if sig_type == "OPEN_BTTS":
        outcome = "WIN" if (ft_h >= 1 and ft_a >= 1) else "LOSS"
        scored = "Y" if (ft_h + ft_a) > (sc_h + sc_a) else "N"
        return "BTTS Yes", outcome, scored

    if sig_type == "OPEN_GAME":
        outcome = "WIN" if (ft_h + ft_a) > (sc_h + sc_a) else "LOSS"
        return f"Over {sc_h + sc_a + 0.5}", outcome, ("Y" if outcome == "WIN" else "N")

    # Team-based signals: TRAILING_SIEGE, EARLY_PUSH, RED_CARD, CLASS_GAP_HT[S/A/B]
    target = sig_key.split(" -> ", 1)[1].strip() if " -> " in sig_key else ""
    is_home = (target == row["home"])
    my_ft, opp_ft = (ft_h, ft_a) if is_home else (ft_a, ft_h)
    my_sc, opp_sc = (sc_h, sc_a) if is_home else (sc_a, sc_h)
    scored = "Y" if my_ft > my_sc else "N"

    if sig_type == "TRAILING_SIEGE" or (sig_type.startswith("CLASS_GAP_HT") and my_sc < opp_sc):
        outcome = "WIN" if my_ft >= opp_ft else "LOSS"
        return ("1X" if is_home else "X2"), outcome, scored

    # EARLY_PUSH / RED_CARD / level CLASS_GAP_HT[S/A/B] primary grade: Draw No Bet (DNB)
    if my_ft > opp_ft:
        outcome = "WIN"
    elif my_ft == opp_ft:
        outcome = "PUSH"
    else:
        outcome = "LOSS"
    return "DNB", outcome, scored

def main():
    if not ALERTS_FILE.exists():
        print("No board_alerts.csv found yet. Run live_board.py during live matches first.")
        return

    with ALERTS_FILE.open("r", encoding="utf-8", newline="") as f:
        alerts = list(csv.DictReader(f))

    already = set()
    existing_rows = []
    if SETTLED_FILE.exists():
        with SETTLED_FILE.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))
            for r in existing_rows:
                already.add((r["match_id"], r["signal_key"]))

    pending = [a for a in alerts if (a["match_id"], a["signal_key"]) not in already]
    if pending:
        unique_matches = list({(a["match_id"], a["league"]) for a in pending})
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = dict(ex.map(fetch_final_score, unique_matches))

        newly_settled = []
        for a in pending:
            ft = results.get(a["match_id"])
            if not ft:
                continue
            ft_h, ft_a = ft
            mkt, outcome, scored = grade_alert(a, ft_h, ft_a)
            newly_settled.append({
                "logged_at_ist": a["logged_at_ist"],
                "match_id": a["match_id"],
                "league": a["league"],
                "minute": a["minute"],
                "home": a["home"],
                "away": a["away"],
                "alert_score": f"{a['score_h']}-{a['score_a']}",
                "ft_score": f"{ft_h}-{ft_a}",
                "press_h": a["press_h"],
                "press_a": a["press_a"],
                "press_per_min_h": a["press_per_min_h"],
                "press_per_min_a": a["press_per_min_a"],
                "signal_key": a["signal_key"],
                "primary_market": mkt,
                "outcome": outcome,
                "scored_after": scored,
            })

        if newly_settled:
            write_header = not SETTLED_FILE.exists() or SETTLED_FILE.stat().st_size == 0
            with SETTLED_FILE.open("a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=SETTLED_FIELDS)
                if write_header:
                    w.writeheader()
                w.writerows(newly_settled)
            existing_rows.extend(newly_settled)
            print(f"Settled {len(newly_settled)} new alert(s) -> {SETTLED_FILE.name}")
        else:
            print(f"0 newly finished matches ({len(pending)} alert(s) still live/pending).")
    else:
        print("All logged alerts are already settled.")

    if not existing_rows:
        return

    stats = defaultdict(lambda: {"WIN": 0, "PUSH": 0, "LOSS": 0, "SCORED": 0})
    for r in existing_rows:
        st = r["signal_key"].split(" -> ")[0].strip()
        stats[st][r["outcome"]] += 1
        if r["scored_after"] == "Y":
            stats[st]["SCORED"] += 1

    print("\n=== LIVE SIGNAL PERFORMANCE (PAPER AUDIT) ===")
    print(f"{'SIGNAL':<18} {'W':<4} {'P':<4} {'L':<4} {'WIN% (ex-P)':<13} {'GOAL AFTER%'}")
    print("-" * 60)
    for st, d in sorted(stats.items()):
        decided = d["WIN"] + d["LOSS"]
        tot = decided + d["PUSH"]
        win_pct = f"{(d['WIN'] / decided * 100):.1f}%" if decided else "—"
        goal_pct = f"{(d['SCORED'] / tot * 100):.1f}%" if tot else "—"
        print(f"{st:<18} {d['WIN']:<4} {d['PUSH']:<4} {d['L' if False else 'LOSS']:<4} {win_pct:<13} {goal_pct}")

if __name__ == "__main__":
    main()
