"""Second odds source: OddsPapi (oddspapi.io), Pinnacle and Dafabet pre-match prices.

board() returns events in The Odds API's shape, so paper.parse_event() reads both sources alike.
Free plan: 250 requests a month. One run costs 1 request for the fixtures, then 2 per 5 leagues playing.
Settling a bet that ESPN has no score for (all of Indonesia) costs 1.
"""
import os
import time
from datetime import datetime, timedelta

import requests

from core import ODDSPAPI

URL = "https://api.oddspapi.io/v4"
KEY_NAME = "ODDS_API_KEY_2"
BOOKS = ("pinnacle", "dafabet")     # the benchmark, and the book the bets are placed at
BATCH = 5                           # most tournaments one odds request accepts
OLDEST = timedelta(hours=24)        # a stopped feed's last prices are used up to this age
MIN_INTERVAL = 1.0                  # seconds between calls; the documented minimum is 0.5
FULL_TIME, OVER_UNDER = "101", "1010"                               # market ids
OUTCOMES = {FULL_TIME: ("101", "102", "103"), OVER_UNDER: ("1010", "1011")}  # home draw away | over under 2.5
# The same answer also carries these, at no extra request (ids read from /markets, Dec 2026).
DNB, BTTS, DOUBLE = "10214", "104", "101902"
OUTCOMES |= {DNB: ("10214", "10215"), BTTS: ("104", "105"), DOUBLE: ("101902", "101903", "101904")}
LINES = {"108": 1.5, "10166": 1.75, "10168": 2.0, "10170": 2.25, OVER_UNDER: 2.5, "10172": 2.75, "10174": 3.0,
         "10176": 3.25, "1012": 3.5, "10178": 3.75, "10180": 4.0, "10182": 4.25, "1014": 4.5}
# Asian Handicap from the home side (oddspapi.io/blog/asian-handicap-api-cross-book-odds lists -0.5 and 0; +0.5 follows from its even
# steps). paper.options() ignores a line whose price doesn't fit the match, so a wrong id can't reach a pick.
HANDICAPS = {"1068": -0.5, "1072": 0.0, "1076": 0.5}
OUTCOMES |= {m: (m, str(int(m) + 1)) for m in (*LINES, *HANDICAPS)}

def enabled():
    return bool(os.environ.get(KEY_NAME))

def owns(event_id):
    """OddsPapi ids look like id1000001772221516; The Odds API uses 32 hex characters."""
    return str(event_id).startswith("id")

def get(path, **params):
    """GET, or None after printing why. Never prints the key."""
    key = os.environ[KEY_NAME].strip()
    for attempt in range(3):
        time.sleep(MIN_INTERVAL * (attempt + 1))
        try:
            r = requests.get(f"{URL}/{path}", params={"apiKey": key, **params}, timeout=60)
        except requests.RequestException as err:
            print(f"[!] OddsPapi unreachable for {path}: {type(err).__name__}")
            return None
        if r.status_code == 429 and "RATE_LIMITED" in r.text:
            continue
        break
    if r.status_code != 200:
        print(f"[!] OddsPapi error {r.status_code} for {path}: {r.text[:150].replace(key, '[key]')}")
        return None
    return r.json()

def requests_left():
    """Requests left this month (this check is free), or None if it cannot be read."""
    account = get("account")
    try:
        subs = account["subscriptions"]
        active = [s for s in subs if s.get("subscription_id", s.get("id")) == account.get("current_subscription_id")]
        sub = (active or subs)[0]
        return int(sub["request_limit"]) - int(sub["request_count"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None

def final_score(event_id):
    """(home, away) after 90 minutes for a finished match, or None. Costs 1 request."""
    try:
        periods = get("scores", fixtureId=event_id)["scores"]["periods"]
        if "fulltime" not in periods:
            return None
        halves = periods["p1"], periods["p2"]     # extra time, if any, is not in these
        return tuple(sum(int(h[side]) for h in halves) for side in ("participant1Score", "participant2Score"))
    except (KeyError, TypeError, ValueError):
        return None

def _prices(book, market, stopped=False):
    """Decimal prices for one market in OUTCOMES order, or None if any outcome is missing or suspended.
    stopped: the book's whole feed is down, so its last prices are read although it is marked inactive."""
    m = book.get("markets", {}).get(market)
    if not m or not m.get("marketActive") or book.get("suspended") or not (stopped or book.get("bookmakerIsActive")):
        return None
    out = []
    for outcome in OUTCOMES[market]:
        quote = m.get("outcomes", {}).get(outcome, {}).get("players", {}).get("0", {})
        if not quote.get("active") or not quote.get("price") or quote["price"] <= 1:
            return None
        out.append(float(quote["price"]))
    return out

def _last_change(books):
    """Newest price change in these books, as a UTC datetime, or None."""
    stamps = [q["changedAt"] for b in books for m in b.get("markets", {}).values() for o in m.get("outcomes", {}).values()
              for q in o.get("players", {}).values() if q.get("changedAt")]
    return datetime.fromisoformat(max(stamps).replace("Z", "+00:00")) if stamps else None

def _bookmaker(name, book, home, away, stopped=False):
    markets = []
    if p := _prices(book, FULL_TIME, stopped):
        markets.append({"key": "h2h", "outcomes": [{"name": n, "price": x} for n, x in zip((home, "Draw", away), p)]})
    totals = [{"name": n, "price": x, "point": line} for m, line in LINES.items() if (p := _prices(book, m, stopped))
              for n, x in zip(("Over", "Under"), p)]
    if totals:
        markets.append({"key": "totals", "outcomes": totals})
    for m, key, names in ((DNB, "draw_no_bet", (home, away)), (BTTS, "btts", ("Yes", "No")),
                          (DOUBLE, "double_chance", ("1X", "12", "X2"))):
        if p := _prices(book, m, stopped):
            markets.append({"key": key, "outcomes": [{"name": n, "price": x} for n, x in zip(names, p)]})
    for m, line in HANDICAPS.items():
        if p := _prices(book, m, stopped):
            markets.append({"key": "spreads", "line": line, "outcomes": [{"name": n, "price": x} for n, x in zip((home, away), p)]})
    return {"key": name, "markets": markets} if markets else None

def board(codes, start, hours):
    """({code: [events]}, [codes to fetch elsewhere]) for matches kicking off within `hours` of `start`.

    A league with no match is in neither. A league with matches but no prices is in the second list.
    """
    codes = [c for c in codes if c in ODDSPAPI]
    code_of = {ODDSPAPI[c]: c for c in codes}
    left = requests_left()
    if left is not None and left < 1:
        print("[!] OddsPapi: no requests left this month.")
        return {}, codes
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    found = get("fixtures", sportId=10, statusId=0,
                **{"from": start.strftime(stamp), "to": (start + timedelta(hours=hours)).strftime(stamp)})
    if found is None:
        return {}, codes
    fixtures = {f["fixtureId"]: f for f in found if f.get("tournamentId") in code_of}
    playing = sorted({f["tournamentId"] for f in fixtures.values()})
    cost = len(BOOKS) * -(-len(playing) // BATCH)
    if left is not None and left - 1 < cost:
        print(f"[!] OddsPapi: {left - 1} requests left this month, this run needs {cost}.")
        return {}, [code_of[t] for t in playing]

    quotes, dafabet = {}, {}    # fixture id -> [bookmakers], fixture id -> what Dafabet sent
    for i in range(0, len(playing), BATCH):
        ids = ",".join(map(str, playing[i:i + BATCH]))
        for name in BOOKS:
            for row in get("odds-by-tournaments", tournamentIds=ids, bookmaker=name) or []:
                f = fixtures.get(row["fixtureId"])
                book = row.get("bookmakerOdds", {}).get(name)
                if f and book and name == BOOKS[1]:
                    dafabet[row["fixtureId"]] = book
                elif f and book:
                    bm = _bookmaker(name, book, f["participant1Name"], f["participant2Name"])
                    if bm:
                        quotes.setdefault(row["fixtureId"], []).append(bm)
    # One inactive match has lost its prices. All of them inactive means OddsPapi has stopped reading Dafabet (30 Dec 2026).
    stopped = bool(dafabet) and not any(b.get("bookmakerIsActive") for b in dafabet.values())
    seen = _last_change(dafabet.values()) if stopped else None
    usable = not stopped or (seen and start - seen <= OLDEST)
    priced = 0
    for fid, book in dafabet.items() if usable else ():
        f = fixtures[fid]
        if bm := _bookmaker(BOOKS[1], book, f["participant1Name"], f["participant2Name"], stopped):
            quotes.setdefault(fid, []).append(bm)
            priced += 1
    if stopped and priced:
        print(f"[!] Dafabet: OddsPapi's feed stopped. Using its last prices, from {seen:{stamp}}.")
    elif quotes and not priced:
        print(f"[!] Dafabet: OddsPapi sent {len(dafabet)} matches but no usable price. The picks show which price to look for instead.")
    out = {}
    for fid, books in quotes.items():
        f = fixtures[fid]
        out.setdefault(code_of[f["tournamentId"]], []).append({
            "id": fid, "commence_time": f["startTime"], "home_team": f["participant1Name"],
            "away_team": f["participant2Name"], "bookmakers": books,
            **({"old": seen.isoformat(timespec="minutes")} if stopped and fid in dafabet and any(b["key"] == BOOKS[1] for b in books) else {})})
    print(f"OddsPapi: {1 + cost} requests used"
          + (f", {left - 1 - cost} left this month" if left is not None else ""))
    return out, [code_of[t] for t in playing if code_of[t] not in out]
