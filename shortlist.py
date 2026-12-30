import json, re, subprocess, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
APP = Path(__file__).resolve().parent
WATCH_FILE = APP / "live_watch.json"
TTL_HOURS = 36

TIER_META = [
    ("S", "TIER S: NUCLEAR GIANTS (Fav <=1.35 | Opp >=7.0 or >=5.0x) — LIVE CLASS_GAP_HT"),
    ("A", "TIER A: STRONG CLASS GAP (Fav <=1.55 | Opp >=5.0 or >=3.3x) — HYBRID"),
    ("B", "TIER B: CURATED FAVORITES (Fav <=1.75 | Ratio >=2.5x) — PRE-MATCH + DOMINANT LIVE"),
    ("C", "TIER C: BALANCED / TIGHT (Fav <=2.15 or Low Ratio) — DNB / DC / TOTALS"),
    ("D", "TIER D: EXPERIMENTAL / HIGH-VARIANCE (Fav >2.15) — PAPER / BOOSTER"),
]

def classify_tier(h: float, d: float, a: float) -> dict:
    fav_side = "H" if h <= a else "A"
    fav_ml = h if fav_side == "H" else a
    opp_ml = a if fav_side == "H" else h
    ratio = round(opp_ml / fav_ml, 2) if fav_ml > 0 else 0.0

    if fav_ml <= 1.35 and (opp_ml >= 7.00 or ratio >= 5.0):
        tier, draw_trap = "S", (d < 4.75)
    elif fav_ml <= 1.55 and (opp_ml >= 5.00 or ratio >= 3.3):
        tier, draw_trap = "A", (d < 4.00)
    elif fav_ml <= 1.75 and ratio >= 2.5:
        tier, draw_trap = "B", (d < 3.70)
    elif fav_ml <= 2.15:
        tier, draw_trap = "C", (d < 3.50)
    else:
        tier, draw_trap = "D", False

    return {
        "fav_side": fav_side, "pre_ml": fav_ml, "draw_ml": d,
        "opp_ml": opp_ml, "odds_ratio": ratio, "tier": tier, "draw_trap": draw_trap,
    }

def parse_header_teams(header: str):
    parts = [p.strip() for p in header.split("|")]
    lg = parts[0] if parts else ""
    matchup = next((p for p in reversed(parts) if re.search(r"\s+vs?\.?\s+", p, re.I)), "")
    if not matchup:
        return lg, "", ""
    sides = re.split(r"\s+vs?\.?\s+", matchup, maxsplit=1, flags=re.I)
    return (lg, sides[0].strip(), sides[1].strip()) if len(sides) == 2 else (lg, "", "")

def saved_fixtures(hours):
    """Matches in the saved slate (PAPERBOOK_DIR, or this folder) kicking off within `hours`. No credits."""
    import comeback
    import paper
    import picks
    rows, start = [], paper.now()
    slate, _ = picks.load(start)
    for r in slate:
        ko = paper.iso(r["kickoff_utc"])
        if not start < ko <= start + timedelta(hours=hours):
            continue
        quoted = all(r[k] for k in ("odds_h", "odds_d", "odds_a"))
        if not quoted and not all(r[k] and float(r[k]) > 0 for k in ("p_h", "p_d", "p_a")):
            continue
        h, d, a = ([float(r[k]) for k in ("odds_h", "odds_d", "odds_a")] if quoted else
                   [round(1 / float(r[k]), 2) for k in ("p_h", "p_d", "p_a")])
        extra = f"{'MKT' if quoted else 'NO BOOK PRICE, fair odds'} H {h} | D {d} | A {a}"
        if r["odds_o25"] and r["odds_u25"]:
            extra += f" | O2.5 {r['odds_o25']} | U2.5 {r['odds_u25']}"
        rows.append({"lg": r["league"], "home": r["home"], "away": r["away"], "h": h, "d": d, "a": a,
                     "header": f"{r['league']} | {ko.astimezone(IST):%d %b %H:%M} IST | {r['home']} v {r['away']}",
                     "extra": extra, "advice": picks.plan_line(r) + f"\n    Our price for each bet: {picks.lowest_prices(r)}".replace(" (no price saved)", "").replace("(no price saved, our estimate)", "(our estimate)")
                     + (f"\n    If one goal behind, win or draw / win: {p}" if (p := comeback.plan(r)) else ""),
                     "comeback": comeback.favourite(r)})
    return rows

def upsert_live_watch(new_entries):
    now = datetime.now(IST)
    cutoff = now - timedelta(hours=TTL_HOURS)
    existing = {}
    if WATCH_FILE.exists():
        try:
            for item in json.loads(WATCH_FILE.read_text(encoding="utf-8")):
                ts_str = item.get("captured_at_ist", "")
                try:
                    ts = datetime.fromisoformat(ts_str)
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=IST)
                    if ts >= cutoff:
                        existing[item["key"]] = item
                except ValueError:
                    continue
        except Exception:
            existing = {}

    for item in new_entries:
        existing[item["key"]] = item

    tier_rank = {"S": 0, "A": 1, "B": 2, "C": 3, "D": 4}
    payload = sorted(
        existing.values(),
        key=lambda x: (tier_rank.get(x.get("tier", "D"), 9), x.get("pre_ml", 9.9)),
    )
    WATCH_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_fetch = "--no-fetch" in sys.argv
    every_league = ["--extra"] if "--all" in sys.argv else []   # adds JPN AUS KSA and domestic cups
    hours = args[0] if args else "24"

    fixtures = {}  # key -> dict
    if not no_fetch:
        cmd = [sys.executable, str(APP / "paper.py"), "signals", *every_league, "--hours", hours]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("ERROR: paper.py signals failed:\n" + (res.stderr or res.stdout), file=sys.stderr)
            sys.exit(res.returncode)
        out = res.stdout
        if any(err in out for err in ("Odds API error", "Odds API unreachable")):
            print("[!] Odds API problem: some leagues are missing or show older saved prices.\n"
                  + "\n".join(l for l in out.splitlines() if l.startswith("[!]")), file=sys.stderr)

        for b in re.split(r"\n(?=[A-Z0-9]{2,6} \| )", out):
            lines = [l.strip() for l in b.strip().splitlines() if l.strip()]
            if not lines or "IST |" not in lines[0] or any("MAX_GAP" in l for l in lines):
                continue
            header = lines[0]
            m_1x2 = next((l for l in lines if l.startswith("1x2 Min odds")), "")
            m_ou = next((l for l in lines if l.startswith("ou25 Min odds")), "")
            m = re.search(r"H (\d+\.\d+) \| D (\d+\.\d+) \| A (\d+\.\d+)", m_1x2)
            if not m:
                continue
            h, d, a = map(float, m.groups())
            lg, home, away = parse_header_teams(header)
            if home and away:
                key = f"{lg}|{home.lower()}|{away.lower()}"
                fixtures[key] = {
                    "lg": lg, "home": home, "away": away, "h": h, "d": d, "a": a,
                    "header": header, "extra": m_1x2 + (f"\n -> {m_ou}" if m_ou else ""),
                }

    # Always add the saved board (0 API credits; also has the cups and leagues without a model)
    for row in saved_fixtures(float(hours)):
        fx = fixtures.setdefault(f"{row['lg']}|{row['home'].lower()}|{row['away'].lower()}", row)
        fx["advice"], fx["comeback"] = row["advice"], row["comeback"]
    if not fixtures:
        print(f"No saved matches kick off in the next {hours}h.")

    tiered = {k: [] for k, _ in TIER_META}
    watch_records = []
    now_iso = datetime.now(IST).isoformat(timespec="seconds")

    for key, fx in fixtures.items():
        info = classify_tier(fx["h"], fx["d"], fx["a"])
        t = info["tier"]
        flag = " [DRAW_TRAP]" if info["draw_trap"] else ""
        meta_line = f" -> Tier {t} | Fav @{info['pre_ml']:.2f} | Opp @{info['opp_ml']:.2f} ({info['odds_ratio']:.2f}x) | Draw @{fx['d']:.2f}{flag}"
        entry_txt = f"{fx['header']}\n{meta_line}\n -> {fx['extra']}"
        if fx.get("advice"):
            entry_txt += f"\n => {fx['advice']}"
        tiered[t].append((info["pre_ml"], entry_txt))

        if t in ("S", "A", "B"):
            fav_team = fx["home"] if info["fav_side"] == "H" else fx["away"]
            watch_records.append({
                "key": key, "league": fx["lg"], "home": fx["home"], "away": fx["away"],
                "fav_side": info["fav_side"], "fav_team": fav_team, "tier": t,
                "pre_ml": info["pre_ml"], "draw_ml": info["draw_ml"], "opp_ml": info["opp_ml"],
                "odds_ratio": info["odds_ratio"], "draw_trap": info["draw_trap"],
                "captured_at_ist": now_iso, "header": fx["header"],
                # pre-match chances for the favourite-behind alert (comeback.py)
                "fair": fx["comeback"][1] if fx.get("comeback") and fx["comeback"][0] == info["fav_side"] else None,
            })

    for t_code, title in TIER_META:
        items = sorted(tiered[t_code], key=lambda x: x[0])
        if not items:
            continue
        print(f"\n=== {title} ({len(items)}) ===")
        for _, text in items:
            print(text)
            print("-" * 62)

    active = upsert_live_watch(watch_records)
    counts = {k: sum(1 for x in active if x.get("tier") == k) for k in ("S", "A", "B")}
    print("PLACE or LOOK is the same bet as in Today's picks. 'Our price' is 100 / chance, before kickoff.")
    print(
        f"\n[Live Watch Bridge -> {WATCH_FILE.name}: +{len(watch_records)} new | "
        f"Active: S={counts['S']} A={counts['A']} B={counts['B']} (Total {len(active)})]"
    )

if __name__ == "__main__":
    main()
