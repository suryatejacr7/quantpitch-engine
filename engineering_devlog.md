# QuantPitch — Engineering Devlog

## 2026-12-13 — v2.1: Live Radar Upgrades & Automated Shortlist
* **Bug Fix (`radar.py`):** Fixed live clock parsing for ESPN `STATUS_HALFTIME` / `"HT"` states, which previously evaluated to minute `0` and caused halftime opportunities to be missed by the `30'–75'` scanner window. Normalized halftime state to `45`.
* **Feature (`radar.py`):** Expanded live anomaly alerts to output structured market classifications (`ML`, `DNB`, `1X/X2 Double Chance`, and `BTTS`) based on scoreline deficit and Shots on Target volume.
* **Feature (`shortlist.py`):** Built a standalone CLI wrapper to filter the 24-hour multi-league output into a compact playable shortlist (`1.40–2.15` fair odds) while automatically routing `<1.40` favorites to the live radar watchlist.
* **Entity Resolution (`teams.json`):** Added provider name mappings for `CA Osasuna` and `Torku Konyaspor` to resolve cross-API mismatches.
* **Verification:** Confirmed all 15/15 unit tests in `test_paperbook.py` pass after patching.

## 2026-12-12 — v2.0: 13,586-Match Backtest & Hybrid Architecture Pivot
* Completed historical log-loss evaluation across 10 core European leagues (`0.9929` Dixon-Coles vs. `0.9751` sharp market benchmark).
* Pivoted pre-match pricing to 100% sharp no-vig consensus with a `+3% EV` buffer and `12% MAX_GAP` divergence circuit-breaker.
* Added 6 extra leagues (`UCL`, `UEL`, `SC0`, `B1`, `JPN`, `AUS`) to the live radar and odds pipeline without requiring historical CSV fitting.