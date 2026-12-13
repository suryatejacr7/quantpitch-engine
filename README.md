# AI_DAFA v2: paper-trading football forecaster and live radar

Research tool. It places no bets and suggests no stakes.

## Leagues
- Core (modelled): E0 D1 SP1 I1 F1 E1 D2 N1 P1 T1
- Extra (no model; radar and Pinnacle price check): UCL UEL SC0 B1 JPN AUS

## Backtest (July 2022 to Sept 2026, 13,586 matches, walk-forward)
Log loss, lower is better: 1X2 model 0.993 vs bookmaker 0.975. The model is worse than the
bookmaker in **all 10 leagues**, on both 1X2 and Over/Under 2.5, and gets 0 weight in the blend.
Flat bets at model EV >= 0 lost 14% on 1X2. Per-league figures: `backtest_report.json`.
Bookmaker = Bet365 pre-match (not closing). Data: github.com/xgabora/Club-Football-Match-Data-2000-2025.
Model settings were chosen on E0 E1 D2 N1 P1, 2019-22.

## Setup
Windows PowerShell, inside this folder:

    pip install -r requirements.txt
    setx ODDS_API_KEY "your-key"     # then open a new window
    python test_paperbook.py

Colab:

    !unzip -o AI_DAFA.zip
    from google.colab import drive, userdata; drive.mount('/content/drive')
    import os
    os.environ['ODDS_API_KEY'] = userdata.get('ODDS_API_KEY')
    os.environ['PAPERBOOK_DIR'] = '/content/drive/MyDrive/paperbook'
    !python AI_DAFA/paper.py signals

## Commands
    python paper.py signals                      # 10 core leagues with fixtures in 36h
    python paper.py signals --leagues E0,SP1 --hours 12
    python paper.py signals --extra              # add the 6 extra leagues
    python paper.py close                        # within 45 min of kickoffs
    python paper.py settle
    python paper.py report
    python paper.py alerts
    python paper.py log-live                     # lists alerts and prompts
    python paper.py log-live --id 3 --odds 1.85 --market dnb --score 0-1

## Reading the output
- **Min odds (+3% EV)**: 3% above the value implied by Pinnacle's margin-free price. It is a price
  threshold, not proof of an edge. DNB and 1X/X2 are thresholds derived from 1X2, not quoted odds.
- **Radar tags**: fixed rules on live stats, never backtested. Window 30'-75' by match clock.
  DOMINANT_FAVORITE = top 5 rating, at least 0.25 above the opponent, level or 0-1 down, on top in
  shots on target and corners. Needs `ratings_cache.json` (written by `signals`).

## Settlement
- Core leagues: football-data.co.uk results.
- Extra leagues: Odds API scores (2 credits per league). Only covers the last 3 days, so settle soon.
  In cup knockouts check the score is the 90-minute one.
- Live: ESPN full-time score. A "next goal" row where both teams scored later needs
  `log-live --mark N --result won|lost`.

## Quota
Fixture check is free (ESPN, with the Odds API events list as backup). Each league with fixtures
costs 2 credits for `signals` and 2 for `close`. All 10 core at once is 20.

## Not tested against live services
football-data.co.uk, The Odds API, ESPN and Colab were unreachable where this was built. Tested with
mocks. On the first run check the fixture list and any unknown team names (add them to `teams.json`).
