"""Prices and bets typed in plain words, for the notebook. No AI and no odds requests, only simple rules.

Prices, separated by commas or new lines:   Buriram 1.38, Arsenal dnb 1.25, Villa btts 1.50, Chelsea or draw 1.22, Man United over 2.5 1.80
Bets, one on each line, stake and result in any order:
    Buriram win 1.38 150 won
    Arsenal + Celtic 2.40 100 lost
    Chelsea dnb 1.35 150                 (no result yet: send the same line again with won, lost or refund)
    United btts 1.60 100 cashout 135

  python typed.py bets "Buriram win 1.38 150 won"        read, show, save to bets.csv in quantpitch-ledger (GITHUB_PAT)
"""
import csv
import io
import json
import re
import sys
import unicodedata
from datetime import datetime

import paper

FILE = "typed_prices.txt"       # in PAPERBOOK_DIR: the prices typed in Today's picks, read again by the tier list
SAME = {"utd": "united", "manchester": "man", "spurs": "tottenham", "wolverhampton": "wolves"}
FILLER = {"to", "the", "fc", "sc", "at", "on", "v", "vs", "bet", "live", "x"}
KINDS = [       # words -> (bet type, side), first match wins
    (r"\b(?:btts|bts|gg|both teams(?: to score)?)\s+no\b", ("btts", "N")),
    (r"\b(?:btts|bts|gg|both teams(?: to score)?)(?:\s+yes)?\b", ("btts", "Y")),
    (r"\b(?:dnb|draw no bet)\b", ("dnb", None)),
    (r"\b(?:or draw|double chance|dc)\b", ("dc", None)),
    (r"\bover\s*(\d+(?:\.\d+)?)", ("ou", "O")), (r"\bunder\s*(\d+(?:\.\d+)?)", ("ou", "U")),
    (r"\b(?:to win|win|ml|moneyline)\b", ("1x2", None))]
RESULTS = [(r"\b(?:cashed\s*out|cash\s*out|cashout)\b", "cashed out"), (r"\b(?:won|win)\s*$", "won"), (r"\bwon\b", "won"),
           (r"\b(?:lost|loss|lose)\b", "lost"), (r"\b(?:refund(?:ed)?|void|push|returned)\b", "returned")]

def words(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [w for w in (SAME.get(w, w) for w in re.findall(r"[a-z0-9]+", text.replace("'", ""))) if w and w not in FILLER]

def find(text, slate):
    """(row, "H" or "A") for the team in this text. ValueError when no team or more than one fits."""
    want = words(text)
    women = "women" in want or "w" in want
    want = [w for w in want if w not in ("women", "w")]
    fits = lambda name: all(any(x.startswith(w) for x in words(name)) for w in want)
    hits = [(r, side) for r in slate for side, k in (("H", "home"), ("A", "away")) if want and fits(r[k])]
    if len({id(r) for r, _ in hits}) > 1:        # the women's team shares its name with the men's
        hits = [(r, s) for r, s in hits if (r["league"] == "AUSW") == women]
    if not hits and len(want) > 1:              # "Fulham v Arsenal btts" names both teams
        hits = [(r, "H") for r in slate if all(any(x.startswith(w) for x in words(r["home"] + " " + r["away"])) for w in want)]
    if len({id(r) for r, _ in hits}) != 1 or len(hits) != 1:
        names = ", ".join(f"{r['home']} v {r['away']}" for r, _ in hits[:4])
        raise ValueError(f"'{text.strip()}' fits more than one team: {names}" if hits else f"no upcoming match found for '{text.strip()}'")
    return hits[0]

def bet_of(text):
    """(bet type, side or None, goal line or None, the text left over)"""
    for pattern, (kind, side) in KINDS:
        if m := re.search(pattern, text, re.I):
            return kind, side, float(m[1]) if m.groups() else None, text[:m.start()] + " " + text[m.end():]
    return "1x2", None, None, text

def pick(text, slate):
    """(row, market, selection) of a bet in plain words, as in the ledger."""
    kind, side, line, rest = bet_of(text)
    row, team = find(rest, slate)
    if kind == "ou":
        return row, "ou25" if line == 2.5 else f"ou{line:g}", side
    return row, kind, side or ({"H": "1X", "A": "X2"}[team] if kind == "dc" else team)

def put(row, market, sel, price):
    """Write a typed price into a slate row. The saved handicap prices of that match go, so an old one can't beat it."""
    more = json.loads(row.get("more") or "{}")
    book = more.setdefault("book", {})
    book.pop("ah", None)
    def into(store, key, order):
        now = list(store.get(key) or [0] * len(order))
        now[order.index(sel)] = price
        store[key] = now
    if market == "1x2":
        row["odds_h" if sel == "H" else "odds_a"] = str(price)
    elif market == "dnb":
        into(book, "dnb", "HA")
    elif market == "btts":
        into(book, "btts", "YN")
    elif market == "dc":
        into(book, "dc", ("1X", "12", "X2"))
    elif market == "ou25":
        row["odds_o25" if sel == "O" else "odds_u25"] = str(price)
        into(book.setdefault("ou", {}), "2.5", "OU")
    else:
        into(book.setdefault("ou", {}), market[2:], "OU")
    row["more"] = json.dumps(more, separators=(",", ":"))
    flags = [f for f in (row.get("flags") or "").split(" | ") if f and not f.startswith(paper.OLD_PRICE)]
    row["flags"] = " | ".join(flags if "typed" in flags else [*flags, "typed"])

def clear(row):
    """Drop the saved Dafabet prices of a row, before its typed ones go in."""
    more = json.loads(row.get("more") or "{}")
    more.pop("book", None)
    row["more"] = json.dumps(more, separators=(",", ":"))
    row.update(dict.fromkeys(("odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25"), ""))

def prices(text, slate):
    """Put typed prices into the slate. -> what was not understood"""
    problems, seen = [], set()
    for item in filter(None, (x.strip() for x in re.split(r"[,;\n]+", text or ""))):
        m = re.fullmatch(r"(.*?)[\s@]+(\d+(?:\.\d+)?)", item, re.S)
        try:
            if not m or not 1 < float(m[2]) < 100:
                raise ValueError(f"no price at the end of '{item}'")
            row, market, sel = pick(m[1].replace("@", " "), slate)
        except ValueError as err:
            problems.append(str(err))
            continue
        if id(row) not in seen and paper.OLD_PRICE in (row.get("flags") or ""):
            clear(row)          # old and new prices of one match don't mix
        seen.add(id(row))
        put(row, market, sel, float(m[2]))
    return problems

# ---------------------------------------------------------------- the bet log
FIELDS = ["logged_ist", "who", "placed", "kind", "match", "league", "kickoff_ist", "bet", "price", "stake_inr", "strength", "our_chance",
          "lowest_price", "answer_given", "result", "returned_inr", "profit_inr", "note"]

def bet(line, slate):
    """One typed line -> a bets.csv row. ValueError when the price or the stake is missing."""
    text, result, back = line.strip().replace("₹", " rs "), "", None
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text)
    if m := re.search(RESULTS[0][0] + r"\D{0,8}(\d+(?:\.\d+)?)", text, re.I):
        result, back, text = "cashed out", float(m[1]), text[:m.start()] + " " + text[m.end():]
    else:
        last = text.split("+")[-1]
        for pattern, name in RESULTS[1:]:
            if (m := re.search(pattern, last, re.I)) and (name != "won" or m[0].strip().lower() != "win" or re.search(r"\d", last[:m.start()])):
                result = name
                text = text[:len(text) - len(last)] + last[:m.start()] + " " + last[m.end():]
                break
    live = bool(re.search(r"\blive\b", text, re.I))
    kept = re.sub(r"\b(over|under)\s*(\d+(?:\.\d+)?)", lambda m: f"{m[1]}{m[2].replace('.', 'p')}", text, flags=re.I)
    marked = re.search(r"\brs\.?\s*(\d+(?:\.\d+)?)", kept, re.I) or re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*rs\b", kept, re.I)
    stake = float(marked[1]) if marked else None
    if marked:
        kept = kept[:marked.start()] + " " + kept[marked.end():]
    numbers = [(float(m[0]), "." in m[0], m) for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", kept)]
    price = next((x for x in numbers if x[1] and 1 < x[0] < 100), None)
    rest = [x for x in numbers if x is not price]
    if stake is None and rest:
        stake = rest.pop()[0]
    if not price or not stake:
        raise ValueError(f"needs a price like 1.45 and a stake like 150: '{line.strip()}'")
    if rest:
        raise ValueError(f"has a number too many: '{line.strip()}'")
    for *_, m in sorted(numbers, key=lambda x: -x[2].start()):
        kept = kept[:m.start()] + " " + kept[m.end():]
    kept = re.sub(r"\b(over|under)(\d+)p?(\d*)", lambda m: f"{m[1]} {m[2]}{'.' + m[3] if m[3] else ''}", kept.replace("@", " "), flags=re.I)
    kept = re.sub(r"\b(?:live|rs|stake|odds|for)\b", " ", kept, flags=re.I)
    legs = [" ".join(x.split()) for x in kept.split("+") if x.strip()]
    if not legs:
        raise ValueError(f"names no team: '{line.strip()}'")
    found = []
    for leg in legs:
        try:
            r, market, sel = pick(leg, slate)
            found.append((f"{r['home']} v {r['away']}", r["league"], paper.iso(r["kickoff_utc"]).astimezone(paper.IST),
                          paper.bet_name({**r, "market": market, "selection": sel})))
        except ValueError:                      # a match we don't have: keep Surya's own words
            found.append(("", "", None, leg))
    kind = {1: "single", 2: "double", 3: "treble"}.get(len(legs), f"{len(legs)}-leg parlay")
    back = {"won": stake * price[0], "lost": 0.0, "returned": stake}.get(result, back)
    at = [k for _, _, k, _ in found if k]
    number = lambda x: "" if x is None else f"{x:.2f}".rstrip("0").rstrip(".")
    return {**dict.fromkeys(FIELDS, ""), "logged_ist": f"{paper.now().astimezone(paper.IST):%Y-%m-%d %H:%M}", "who": "surya", "placed": "yes",
            "kind": ("live " if live else "") + kind, "match": " + ".join(m or b for m, _, _, b in found), "league": "/".join(dict.fromkeys(x for _, x, _, _ in found if x)),
            "kickoff_ist": f"{min(at):%Y-%m-%d %H:%M}" if at else "", "bet": " + ".join(b for *_, b in found), "price": f"{price[0]:.2f}", "stake_inr": number(stake),
            "result": result, "returned_inr": number(back), "profit_inr": number(None if back is None else back - stake), "note": "Typed in Colab"}

def add(rows, new):
    """Put new bets into the log. The same bet sent again only fills in its result. -> (rows, [(what happened, row)])"""
    rows, said = [dict(r) for r in rows], []
    for n in new:
        same = [r for r in rows if r["note"].startswith("Typed in Colab") and all(r[k] == n[k] for k in ("kind", "price", "stake_inr"))
                and paper.norm(r["bet"]) == paper.norm(n["bet"]) and abs((_day(r) - _day(n)).days) <= 2]
        waiting = [r for r in same if not r["result"]]
        if waiting and n["result"]:
            waiting[-1].update({k: n[k] for k in ("result", "returned_inr", "profit_inr")})
            said.append(("result added", waiting[-1]))
        elif same:
            said.append(("already saved", same[-1]))
        else:
            rows.append(n)
            said.append(("saved", n))
    return rows, said

def _day(r):
    return datetime.strptime(r["logged_ist"][:10], "%Y-%m-%d")

def read_bets(text):
    return list(csv.DictReader(io.StringIO(text)))

def bets_text(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, FIELDS, restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()

def log(text):
    """Read the typed lines, save them on GitHub and show what was understood."""
    import sync
    slate, new = paper.read_slate(), []
    for line in filter(str.strip, re.split(r"[;\n]+", text or "")):
        try:
            new.append(bet(line, slate))
        except ValueError as err:
            print(f"[!] Not saved, {err}")
    if not new:
        return print("Nothing to save. Example: Buriram win 1.38 150 won")
    said = []
    def change(old):
        rows, now = add(read_bets(old), new)
        said[:] = now
        return bets_text(rows)
    problem = sync.edit("bets.csv", change, f"Bets typed in Colab, {paper.now().astimezone(paper.IST):%d %b}")
    if problem:
        print(f"[!] NOT SAVED: {problem}\nPaste these lines to Claude instead:\n" + text.strip())
        return
    for what, r in said:
        result = f"{r['result']}, {float(r['profit_inr']):+.2f}" if r["result"] else "waiting for the result"
        print(f"[{what}] {r['kind']}: {r['bet']} at {r['price']}, ₹{r['stake_inr']} ({result})")
    done = [r for _, r in said if r["result"]]
    if done:
        print(f"Total of these: ₹{sum(float(r['profit_inr']) for r in done):+.2f}")

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "bets":
        raise SystemExit(__doc__)
    log(sys.argv[2])
