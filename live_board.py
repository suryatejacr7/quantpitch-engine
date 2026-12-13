import csv, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
APP = Path(__file__).resolve().parent
LOG_FILE = APP / "board_alerts.csv"

CSV_FIELDS = [
    "logged_at_ist", "match_id", "league", "minute", "clock",
    "home", "away", "score_h", "score_a",
    "sot_h", "sot_a", "sh_h", "sh_a", "crn_h", "crn_a", "red_h", "red_a",
    "press_h", "press_a", "press_per_min_h", "press_per_min_a",
    "signal_key", "signal_text",
]

LEAGUES = [
    ("E0", "eng.1"), ("E1", "eng.2"), ("SP1", "esp.1"), ("I1", "ita.1"),
    ("D1", "ger.1"), ("D2", "ger.2"), ("F1", "fra.1"), ("N1", "ned.1"),
    ("P1", "por.1"), ("T1", "tur.1"), ("B1", "bel.1"), ("SC0", "sco.1"),
    ("UCL", "uefa.champions"), ("UEL", "uefa.europa"), ("UECL", "uefa.europa.conf"),
    ("MLS", "usa.1"),
]

def fetch_league(item):
    code, slug = item
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception:
        return []

    out = []
    for ev in data.get("events", []):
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

        # Count red cards from match event details as fallback (scoreboard stats often omit them)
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
            sides[ha] = {
                "name": c.get("team", {}).get("shortDisplayName", c.get("team", {}).get("displayName", "?")),
                "g": goals, "sot": sot, "sh": shots, "crn": crn, "red": reds, "p": pressure,
            }
        if "home" in sides and "away" in sides:
            out.append({
                "id": str(ev.get("id", "")),
                "lg": code, "min": minute, "clk": clock_lbl,
                "H": sides["home"], "A": sides["away"],
            })
    return out

def analyze(m):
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
    with ThreadPoolExecutor(max_workers=12) as ex:
        rows = [m for sub in ex.map(fetch_league, LEAGUES) for m in sub]

    for m in rows:
        m["sigs"] = analyze(m)
        m["max_p"] = max(m["H"]["p"], m["A"]["p"])

    rows.sort(key=lambda x: (len(x["sigs"]) > 0, x["max_p"]), reverse=True)
    now = datetime.now(IST).strftime("%H:%M:%S IST")
    print(f"\n=== LIVE PRESSURE BOARD ({now} | {len(rows)} live | {time.time()-t0:.1f}s) ===")
    if not rows:
        print("No live matches across the 16 tracked leagues right now.")
        return

    print(f"{'LG':<4} {'MIN':<4} {'MATCH':<34} {'SCR':<5} {'SoT':<7} {'SH':<7} {'CRN':<7} {'PRESS':<11}")
    print("-" * 86)
    for m in rows:
        H, A = m["H"], m["A"]
        match_str = f"{H['name']} v {A['name']}"[:34]
        scr = f"{H['g']}-{A['g']}"
        sot = f"{H['sot']}-{A['sot']}"
        sh  = f"{H['sh']}-{A['sh']}"
        crn = f"{H['crn']}-{A['crn']}"
        prs = f"{H['p']:.0f}-{A['p']:.0f}"
        mark = " *" if m["sigs"] else ""
        print(f"{m['lg']:<4} {m['clk']:<4} {match_str:<34} {scr:<5} {sot:<7} {sh:<7} {crn:<7} {prs:<11}{mark}")
        for s in m["sigs"]:
            print(f"     >>> {s}")

    added = log_new_alerts(rows)
    if added:
        print(f"\n[Logged {added} new alert(s) -> {LOG_FILE.name}]")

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
