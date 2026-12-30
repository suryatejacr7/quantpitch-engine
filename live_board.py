import csv, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

IST = timezone(timedelta(hours=5, minutes=30))
APP = Path(__file__).resolve().parent
LOG_FILE = APP / "board_alerts.csv"
WATCH_FILE = APP / "live_watch.json"

CSV_FIELDS = [
    "logged_at_ist", "match_id", "league", "minute", "clock",
    "home", "away", "score_h", "score_a",
    "sot_h", "sot_a", "sh_h", "sh_a", "crn_h", "crn_a", "red_h", "red_a",
    "press_h", "press_a", "press_per_min_h", "press_per_min_a",
    "signal_key", "signal_text",
]

from core import LIVE_LEAGUES
LEAGUES = list(LIVE_LEAGUES.items())
FAILED = set()   # leagues the last scan could not reach

_STOP_TOKENS = {
    "fc", "cf", "sc", "ac", "as", "afc", "sv", "kv", "kfco", "ssc", "acf",
    "cd", "ud", "sk", "fk", "bk", "rc", "rcd", "sd", "ca", "club", "de",
    "la", "el", "los", "las", "the", "calcio", "sporting", "athletic",
}

def _norm_team(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    toks = [t for t in s.split() if t not in _STOP_TOKENS]
    return " ".join(toks).strip()

def _teams_match(a: str, b: str) -> bool:
    na, nb = _norm_team(a), _norm_team(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if (len(na) >= 4 and na in nb) or (len(nb) >= 4 and nb in na):
        return True
    ta, tb = set(na.split()), set(nb.split())
    return any(len(t) >= 5 for t in (ta & tb))

def load_live_watch():
    if not WATCH_FILE.exists():
        return []
    try:
        return json.loads(WATCH_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []

def find_watch_entry(m, watch_entries):
    if not watch_entries:
        return None
    h_names = (m["H"]["name"], m["H"].get("full_name", ""))
    a_names = (m["A"]["name"], m["A"].get("full_name", ""))
    for entry in watch_entries:
        if entry.get("league") and entry["league"] != m["lg"]:
            continue
        if any(_teams_match(hn, entry.get("home", "")) for hn in h_names) and any(
            _teams_match(an, entry.get("away", "")) for an in a_names
        ):
            return entry
    return None

def espn_days(at=None):
    """The match days to ask ESPN for. Its days follow New York, and without a date it jumps to the next match day while a
    match is still on (seen 30 Dec 2026: Brisbane v Perth, women). Just after midnight there, late matches belong to the day before."""
    at = (at or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    days = [at] if at.hour >= 4 else [at, at - timedelta(days=1)]
    return [f"{d:%Y%m%d}" for d in days]

def fetch_league(item):
    code, slug = item
    events = {}
    for day in espn_days():
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            FAILED.add(code)
            return []
        events |= {ev.get("id"): ev for ev in data.get("events", [])}

    out = []
    for ev in events.values():
        st = ev.get("status", {})
        state = st.get("type", {}).get("state", "")
        if state != "in":
            continue
        clock = str(st.get("displayClock", "0")).strip().upper()
        if clock == "HT" or st.get("type", {}).get("name") == "STATUS_HALFTIME":
            minute = 45
            clock_lbl = "HT"
        else:
            try:
                minute = int(clock.split("'")[0].split("+")[0])
            except ValueError:
                minute = 0
            clock_lbl = f"{minute}'"

        comp = ev.get("competitions", [{}])[0]

        detail_reds = {}
        for d in comp.get("details", []):
            if d.get("redCard"):
                tid = str(d.get("team", {}).get("id", ""))
                if tid:
                    detail_reds[tid] = detail_reds.get(tid, 0) + 1

        sides = {}
        for c in comp.get("competitors", []):
            ha = c.get("homeAway")
            stats = {s.get("name"): s.get("displayValue", "0") for s in c.get("statistics", [])}
            def num(k):
                try: return float(str(stats.get(k, 0)).replace("%", ""))
                except ValueError: return 0.0
            sot = int(num("shotsOnTarget"))
            shots = int(num("totalShots"))
            crn = int(num("wonCorners"))
            tid = str(c.get("team", {}).get("id", ""))
            reds = max(int(num("redCards")), detail_reds.get(tid, 0))
            goals = int(c.get("score") or 0)
            pressure = round(sot * 3.0 + shots * 1.0 + crn * 1.5, 1)
            team_obj = c.get("team", {})
            sides[ha] = {
                "name": team_obj.get("shortDisplayName", team_obj.get("displayName", "?")),
                "full_name": team_obj.get("displayName", ""),
                "g": goals, "sot": sot, "sh": shots, "crn": crn, "red": reds, "p": pressure,
            }
        if "home" in sides and "away" in sides:
            out.append({
                "id": str(ev.get("id", "")),
                "lg": code, "min": minute, "clk": clock_lbl,
                "H": sides["home"], "A": sides["away"],
            })
    return out

def analyze(m, watch_entries=None):
    H, A, mn = m["H"], m["A"], m["min"]
    signals = []
    if not (5 <= mn <= 80):
        return signals

    for side, opp, dc in (("H", "A", "1X"), ("A", "H", "X2")):
        me, them = m[side], m[opp]
        diff = me["g"] - them["g"]

        # 1. Red card edge
        if them["red"] > me["red"] and diff <= 0:
            signals.append(f"RED_CARD -> {me['name']}: ML / DNB / Next Goal")

        # 2. Early push before goal drops (5'-35')
        if 5 <= mn <= 35 and diff <= 0 and me["sot"] >= 2 and me["p"] >= 12 and me["p"] >= max(them["p"], 1) * 1.8:
            signals.append(f"EARLY_PUSH -> {me['name']}: ML / DNB / Next Goal")

        # 3. Trailing by 1 while dominating (20'-80')
        if 20 <= mn <= 80 and diff == -1 and me["p"] >= 16 and me["sot"] >= them["sot"] + 1 and me["p"] >= max(them["p"], 1) * 1.5:
            btts = " / BTTS" if me["g"] == 0 else ""
            signals.append(f"TRAILING_SIEGE -> {me['name']}: {dc} (DC) / DNB{btts}")

    # 4. Open game / BTTS (20'-78')
    if 20 <= mn <= 78:
        tot_g = H["g"] + A["g"]
        tot_sot = H["sot"] + A["sot"]
        if mn <= 60 and abs(H["g"] - A["g"]) <= 1 and H["sot"] >= 2 and A["sot"] >= 2 and H["p"] >= 14 and A["p"] >= 14 and (H["g"] == 0 or A["g"] == 0):
            signals.append(f"OPEN_BTTS -> BTTS Yes / Over {tot_g + 0.5}")
        elif tot_sot >= 7 and tot_g <= 2:
            signals.append(f"OPEN_GAME -> Over {tot_g + 0.5} Goals")

    # 5. Tiered Class-Gap Halftime Discount (35'-55') — v3.5 Heavyweight Attrition
    if 35 <= mn <= 55 and watch_entries:
        entry = find_watch_entry(m, watch_entries)
        if entry:
            tier = entry.get("tier") or ("S" if entry.get("pre_ml", 9.9) <= 1.35 else "A")
            fav_side = entry.get("fav_side")
            if tier in ("S", "A", "B") and fav_side in ("H", "A"):
                opp = "A" if fav_side == "H" else "H"
                dc = "1X" if fav_side == "H" else "X2"
                me, them = m[fav_side], m[opp]
                diff = me["g"] - them["g"]

                base_ok = (
                    diff in (0, -1)
                    and me["red"] == 0
                    and (them["sot"] - me["sot"]) < 3
                    and (diff == -1 or me["g"] <= 1)
                )
                tier_ok = (
                    (tier == "S")
                    or (tier == "A" and me["p"] >= them["p"])
                    or (tier == "B" and me["sot"] >= 2 and me["p"] >= max(them["p"], 1) * 1.35)
                )

                if base_ok and tier_ok:
                    pre_ml = float(entry.get("pre_ml", 0.0))
                    ratio = float(entry.get("odds_ratio", 0.0))
                    draw_ml = float(entry.get("draw_ml", 0.0))
                    draw_trap = bool(entry.get("draw_trap", False))
                    meta = f"(pre @{pre_ml:.2f} | {ratio:.1f}x | D@{draw_ml:.2f})"
                    if diff == 0:
                        if draw_trap:
                            signals.append(f"CLASS_GAP_HT[{tier}] -> {me['name']}: DNB / Team O0.5 [DRAW_TRAP] {meta}")
                        else:
                            signals.append(f"CLASS_GAP_HT[{tier}] -> {me['name']}: ML / DNB / Team O0.5 {meta}")
                    else:
                        signals.append(f"CLASS_GAP_HT[{tier}] -> {me['name']}: {dc} (DC) / Reset 0 AH / Team O0.5 {meta}")

    return signals

def load_logged_keys():
    if not LOG_FILE.exists():
        return set()
    keys = set()
    with LOG_FILE.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            keys.add((row.get("match_id", ""), row.get("signal_key", "")))
    return keys

def log_new_alerts(rows):
    seen = load_logged_keys()
    new_rows = []
    ts = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    for m in rows:
        if not m["sigs"]:
            continue
        H, A, mn = m["H"], m["A"], max(m["min"], 1)
        for s in m["sigs"]:
            sig_type = s.split(" -> ")[0].strip()
            sig_key = sig_type if sig_type in ("OPEN_BTTS", "OPEN_GAME") else s.split(":")[0].strip()
            pair = (m["id"], sig_key)
            if pair in seen:
                continue
            seen.add(pair)
            new_rows.append({
                "logged_at_ist": ts, "match_id": m["id"], "league": m["lg"],
                "minute": m["min"], "clock": m["clk"],
                "home": H["name"], "away": A["name"],
                "score_h": H["g"], "score_a": A["g"],
                "sot_h": H["sot"], "sot_a": A["sot"],
                "sh_h": H["sh"], "sh_a": A["sh"],
                "crn_h": H["crn"], "crn_a": A["crn"],
                "red_h": H["red"], "red_a": A["red"],
                "press_h": H["p"], "press_a": A["p"],
                "press_per_min_h": round(H["p"] / mn, 2),
                "press_per_min_a": round(A["p"] / mn, 2),
                "signal_key": sig_key, "signal_text": s,
            })
    if not new_rows:
        return 0
    write_header = not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0
    with LOG_FILE.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerows(new_rows)
    return len(new_rows)

def scan_once():
    t0 = time.time()
    watch_entries = load_live_watch()
    FAILED.clear()
    with ThreadPoolExecutor(max_workers=12) as ex:
        rows = [m for sub in ex.map(fetch_league, LEAGUES) for m in sub]

    for m in rows:
        m["sigs"] = analyze(m, watch_entries)
        m["max_p"] = max(m["H"]["p"], m["A"]["p"])

    rows.sort(key=lambda x: (len(x["sigs"]) > 0, x["max_p"]), reverse=True)
    now = datetime.now(IST).strftime("%H:%M:%S IST")
    print(f"\n=== LIVE PRESSURE BOARD ({now} | {len(rows)} live | {len(watch_entries)} watched | {time.time()-t0:.1f}s) ===")
    if not rows:
        print(f"No live matches across the {len(LEAGUES)} tracked leagues right now.")
        return rows

    print(f"{'LG':<4} {'MIN':<4} {'MATCH':<34} {'SCR':<5} {'SoT':<7} {'SH':<7} {'CRN':<7} {'PRESS':<11}")
    print("-" * 86)
    for m in rows:
        H, A = m["H"], m["A"]
        match_str = f"{H['name']} v {A['name']}"[:34]
        scr = f"{H['g']}-{A['g']}"
        sot = f"{H['sot']}-{A['sot']}"
        sh = f"{H['sh']}-{A['sh']}"
        crn = f"{H['crn']}-{A['crn']}"
        prs = f"{H['p']:.0f}-{A['p']:.0f}"
        mark = " *" if m["sigs"] else ""
        print(f"{m['lg']:<4} {m['clk']:<4} {match_str:<34} {scr:<5} {sot:<7} {sh:<7} {crn:<7} {prs:<11}{mark}")
        for s in m["sigs"]:
            print(f" >>> {s}")

    added = log_new_alerts(rows)
    if added:
        print(f"\n[Logged {added} new alert(s) -> {LOG_FILE.name}]")
    return rows

if __name__ == "__main__":
    if "--watch" in sys.argv:
        idx = sys.argv.index("--watch")
        secs = int(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else 60
        try:
            while True:
                scan_once()
                time.sleep(secs)
        except KeyboardInterrupt:
            print("\nStopped live watch.")
    else:
        scan_once()
