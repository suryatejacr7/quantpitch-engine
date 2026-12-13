import re, subprocess, sys
from pathlib import Path

APP = Path(__file__).resolve().parent
hours = sys.argv[1] if len(sys.argv) > 1 else "24"

cmd = [sys.executable, str(APP / "paper.py"), "signals", "--extra", "--hours", hours]
res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode != 0:
    print("ERROR: paper.py signals failed:\n" + (res.stderr or res.stdout), file=sys.stderr)
    sys.exit(res.returncode)
out = res.stdout
if any(err in out for err in ("Odds API error", "Odds API unreachable")):
    print("ERROR: Odds API failure:\n" + out, file=sys.stderr)
    sys.exit(1)

blocks = re.split(r"\n(?=[A-Z0-9]{2,3} \| )", out)
playable, watch_live = [], []

for b in blocks:
    lines = [l.strip() for l in b.strip().splitlines() if l.strip()]
    if not lines or "IST |" not in lines[0] or any("MAX_GAP" in l for l in lines):
        continue
    header = lines[0]
    m_1x2 = next((l for l in lines if l.startswith("1x2   Min odds")), "")
    m_ou  = next((l for l in lines if l.startswith("ou25  Min odds")), "")
    m = re.search(r"H (\d+\.\d+) \| D (\d+\.\d+) \| A (\d+\.\d+)", m_1x2)
    if not m:
        continue
    h, d, a = map(float, m.groups())
    best = min(h, a)
    entry = f"{header}\n  -> {m_1x2}" + (f"\n  -> {m_ou}" if m_ou else "")
    if 1.40 <= best <= 2.15:
        playable.append((best, entry))
    elif best < 1.40:
        watch_live.append((best, header))

playable.sort(key=lambda x: x[0])
watch_live.sort(key=lambda x: x[0])

print("=== 1. PLAYABLE PRE-MATCH SHORTLIST (COPY-PASTE TO GEMINI) ===")
for _, text in playable[:10]:
    print(text)
    print("-" * 55)

print("\n=== 2. GIANTS <1.40 (SKIP PRE-MATCH — WATCH IN LIVE RADAR) ===")
for _, hdr in watch_live[:6]:
    print(" •", hdr)
