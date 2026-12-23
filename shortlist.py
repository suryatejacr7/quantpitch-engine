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

def parse_today_board(today_out: str):
    """Parse FULL MATCH BOARD rows (captures [mkt-only] cups, KSA, AUS, etc.)."""
    rows = []
    pat = re.compile(
        r"^(\d{1,2}\s+[A-Za-z]{3}\s+\d{2}:\d{2})\s+"        # KO (IST)
        r"([A-Z0-9]{2,6})\s+"                               # League
        r"(.+?)\s+v\s+(.+?)\s+"                             # Home v Away
        r"(?:\d+(?:\.\d+)?-\d+(?:\.\d+)?|[—–-])\s+"         # xG (or —)
        r"\d{1,3}/\d{1,3}/\d{1,3}\s+"                       # H/D/A % (skip)
        r"(?:\d{1,3}%|[—–-])\s+"                            # O2.5
        r"(?:\d{1,3}%|[—–-])\s+"                            # BTTS
        r"(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)"  # MKT H/D/A
        r"(?:\s|$)"
    )
    for line in today_out.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        ko, lg, home, away, h, d, a = m.groups()
        rows.append({
            "lg": lg.strip(), "home": home.strip(), "away": away.strip(),
            "h": float(h), "d": float(d), "a": float(a),
            "header": f"{lg.strip()} | {ko.strip()} IST | {home.strip()} v {away.strip()}",
            "extra": f"MKT H {h} | D {d} | A {a}",
        })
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

    # Always merge FULL MATCH BOARD from `paper.py today` (0 API credits; catches [mkt-only] cups)
    today_res = subprocess.run([sys.executable, str(APP / "paper.py"), "today"], capture_output=True, text=True)
    if today_res.returncode == 0:
        for row in parse_today_board(today_res.stdout):
            key = f"{row['lg']}|{row['home'].lower()}|{row['away'].lower()}"
            fixtures.setdefault(key, row)

    tiered = {k: [] for k, _ in TIER_META}
    watch_records = []
    now_iso = datetime.now(IST).isoformat(timespec="seconds")

    for key, fx in fixtures.items():
        info = classify_tier(fx["h"], fx["d"], fx["a"])
        t = info["tier"]
        flag = " [DRAW_TRAP -> DNB]" if info["draw_trap"] else ""
        meta_line = f" -> Tier {t} | Fav @{info['pre_ml']:.2f} | Opp @{info['opp_ml']:.2f} ({info['odds_ratio']:.2f}x) | Draw @{fx['d']:.2f}{flag}"
        entry_txt = f"{fx['header']}\n{meta_line}\n -> {fx['extra']}"
        tiered[t].append((info["pre_ml"], entry_txt))

        if t in ("S", "A", "B"):
            fav_team = fx["home"] if info["fav_side"] == "H" else fx["away"]
            watch_records.append({
                "key": key, "league": fx["lg"], "home": fx["home"], "away": fx["away"],
                "fav_side": info["fav_side"], "fav_team": fav_team, "tier": t,
                "pre_ml": info["pre_ml"], "draw_ml": info["draw_ml"], "opp_ml": info["opp_ml"],
                "odds_ratio": info["odds_ratio"], "draw_trap": info["draw_trap"],
                "captured_at_ist": now_iso, "header": fx["header"],
            })

    for t_code, title in TIER_META:
        items = sorted(tiered[t_code], key=lambda x: x[0])
        if not items:
            continue
        print(f"\n=== {title} ({len(items)}) ===")
        for _, text in items[:10]:
            print(text)
            print("-" * 62)

    active = upsert_live_watch(watch_records)
    counts = {k: sum(1 for x in active if x.get("tier") == k) for k in ("S", "A", "B")}
    print(
        f"\n[Live Watch Bridge -> {WATCH_FILE.name}: +{len(watch_records)} new | "
        f"Active: S={counts['S']} A={counts['A']} B={counts['B']} (Total {len(active)})]"
    )

if __name__ == "__main__":
    main()
