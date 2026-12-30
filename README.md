# AI_DAFA v2: paper-trading football forecaster and live radar

Research tool. It places no bets. Only the daily picks suggest stakes.

## Daily picks (AI_DAFA 3)
    python picks.py nightly                  # after `signals`: forecast, paper log, PICKS.md, phone message
    python picks.py show                     # the same picks again, no odds requests
    python forecast.py test                  # season-by-season test, writes forecast_report.json
    python forecast.py train                 # relearn from cache/, writes forecast.json

`forecast.py` starts from Pinnacle's margin-free price and corrects it with recent form (results against the
odds, shots, shots on target, corners, rest). It learns mostly from where the price ended up at kickoff.
`picks.py` turns that into at most one bet per match: **BET**, **LEAN** (paper only) or **SKIP**, each with its lowest price.

Tested season by season, 2019-20 to December 2026, always learning on earlier seasons only (26,595 matches):

| | Before-kickoff price | This forecast | Closing price |
|---|---|---|---|
| Log loss, 2023-24 on (not used to choose settings) | 0.97417 | **0.97390** | 0.97112 |

It is the first version here that is not worse than the bookmaker, but the gain is small. At one bookmaker's prices (Bet365,
as past Dafabet prices are not available), wins at 1.20 to 2.20:

| Rule | Bets | Won | Profit per bet |
|---|---|---|---|
| Every side | 18,315 | 56% | -3.7% (±1.3) |
| BET | 490 | 67% | +3.1% (±6.8) |
| LEAN | 2,966 | 64% | -0.2% (±2.8) |

The BET profit could be luck. Taking the best price among all bookmakers did better on far more bets:
+2.7% (±1.8) over 14,573, before any stake limits. Draw No Bet, Double Chance, BTTS and goals picks have no such test, because old
prices for them are missing or rarely passed the rule. They keep the older rule (2% over Pinnacle).
Cups and extra leagues use the price with general corrections only, and were not part of the test: they need the
2% margin.

**Two prices that disagree:** no bet and no ticket leg when Dafabet and Pinnacle, margins removed, are more than 8 points
apart. That happened for 2 in 10,000 past prices, so one of them is probably out of date, often after team news.

Today's picks shows the plan, the parlays and the live lists; its DETAILS box adds the older lists and the scoreboard. Cell 2 (`shortlist.py`) sorts the same plan by tier, with the prices to take if
the favourite goes a goal behind. The old "What to do today" cell repeated both, so it is gone (`paper.py today` still prints it).

**Parlays:** the plan's two likeliest winners in each group of kickoffs, 60% or more each, ₹100. A third leg only when all three are at 80%.

**When Dafabet's prices are missing:** OddsPapi can stop reading Dafabet and mark every match inactive (30 Dec 2026). The last prices are then used for up to 24 hours, shown with their time and
never logged as bets. Prices typed in Today's picks go on top (`typed.py`), and cell 2 uses them too.

**Logging bets:** cell 3 reads lines such as `Buriram win 1.38 150 won` and saves them to `bets.csv` in quantpitch-ledger. The token needs write access there; otherwise nothing is saved and it says so.
The older card with quarter-Kelly stakes is gone; the `line` and `model` rows stay in the paper record.

## Football model and scoreboard (version 4)
    python football.py chances "Al Nassr" "Al Hilal" --league KSA     # win, draw, loss from results and shots; --neutral for neutral ground
    python football.py train                                          # test, then relearn; writes football.json and football_ratings.json
    python scoreboard.py add --help                                   # write a call down before its result is known
    python scoreboard.py report

`football.py` never sees a price. It rates every team in the competitions ESPN covers from goals, shots on target and Elo, learns new teams faster and knows
each league's own home edge. On 19,378 later matches it picked the right result 50.5% of the time, the bookmakers 52.0%. Where it was 10 points or more
keener on a team than the bookmakers (2,998 cases) it said 44%, the bookmakers 30%, and 29% won. The page marks those teams "Check first" and lists them last:
of its 65%+ teams, 76% of the others won and 56% of these. It can't see injuries, rotation or need.

**Bet of the day:** the likeliest ticket leg, only if it reaches 75%. In 2020-26 that was 932 bets, 81% won, -2.4 per 100 (±3.1). The day's likeliest leg
without that limit won 78%.

`scoreboard.py` keeps Surya's calls, Claude's and the model's on the same matches in `calls.csv` (quantpitch-ledger), with the reasons, the result and a
review. The nightly job fills in the scores ESPN has.

## Side check for Surya's instinct
    python instinct.py "Al Nassr" "Al Hilal" --bet home --price 1.80 --league KSA --why "score in every match"

One line with BET, FAIR or SKIP, then how the match fits Surya's way of deciding, and the call goes on the scoreboard with our chance next to it. From 30 finished
calls on, `scoreboard.gut` moves our chance by how far those calls beat it, pulled towards zero while there are few, 5 points at most.

A favourite alert during a match also says whether Surya's comeback rule fits: one goal behind, but still likelier to win than the opponent.

## Match sheet
    python checklist.py --date 2026-12-27                    # Surya's checklist on every league match of the day (--brief for one line each)
    python match_sheet.py "Olympiacos" "AEK Athens"          # facts by layer, no prices, about 5 seconds
    python match_sheet.py "Olympiacos" "AEK Athens" --price  # also opening price against the price now
    python match_sheet.py "Olympiacos" "AEK Athens" --live   # score, shots, cards and latest events
    python match_sheet.py "Olympiacos" "AEK Athens" --back away  # make the case for the away team

Free ESPN data, no key: table, home and away records with scorelines, goals over the season, form, goal habits, shots, style, rest,
five seasons of meetings (also at this ground), and the usual starters checked
against the line-up once it is out. It prints NOT FOUND for gaps and lists what must be looked up by hand (team news, coach, xG, referee,
weather). The case at the end (`case.py`) turns the facts into reasons: will each side score, what kind of match that makes and which bet type fits,
the likeliest way the win bet loses, whether poor form came against stronger teams, and whether missing regulars matter.
It never says bet or skip. The steps around it are in `Football/RESEARCH.md` in MD_Setup. Not covered: teams whose league ESPN lacks
(Thailand, Malaysia, UAE, lower Turkish and Saudi divisions).

## Stakes and the tier ladder
The bankroll is read from `bankroll.txt` in the private ledger, or typed with `--bankroll`. A normal bet is ₹100 under ₹2,000, ₹150 from ₹2,000 and ₹200 from ₹3,500;
nothing near the floor of ₹1,200. No daily cap. This is the table in `LADDER.md` (`picks.bet_stake`); the older steps by share of the bankroll are gone.

**The plan** opens Today's picks. One bet per match: a win at 55%+, Draw No Bet at 70%+, BTTS at 60%+ or Double Chance at 75%+ (cut-offs are a judgement, not tested).
At our price (100 / chance) or better it gets the normal stake, up to 5% under it ₹100, and 8% under for a win at 65%+. The chance never moves. A top-quarter team at home to a
bottom-quarter team is also ₹100 at 1.30 to 1.45, and bottom-quarter teams are never backed (tested leagues only, from 8 matches a team). When Dafabet has no price saved, the plan
says which price to look for. Line-ups are not in it. Logged as `plan` and `small`. Win bets on past seasons at Bet365 prices, without line-ups: full price 71% won, -2.8 per ₹100 (±6.2, 412 bets);
up to 5% under 66%, -2.5 (±1.6, 7,310); 5 to 8% under at 65%+ 72%, -2.7 (±6.9, 307). So relaxing cost nothing extra there, but nothing made a profit either.

The tiers (S, A, B by favourite price and opponent ratio) were tested on 37,000 matches: they sort matches by safety but every
tier loses 1.6% to 3.3% at one bookmaker's prices, so a tier alone is not a reason to bet. The half-time table gives lowest live
prices for tier S, A and B favourites; no live prices are on file, so its profit is unknown.

## Quick live check
    python live_check.py serve               # the page behind the "Quick live check" cell
    python live_check.py ask Olympiacos btts 1.85 --me bet
    python live_check.py record              # settle, then compare your calls with the system's
    python live_train.py collect 202307 202612 && python live_train.py fit      # relearn (free ESPN data)

Type a live price and get **BET**, **FAIR** or **SKIP** with the chance, the lowest price and one reason. BET pays at least 5% more
than fair (10% in leagues the test did not cover), FAIR is about the right price, SKIP pays too little, or so much that the feed is
probably missing news. It gives no answer before minute 5, after minute 85, at a lead of four or more, or two red cards apart.

`live_model.py` starts from the price before kickoff and moves it by the minute, score, red cards and shots. Learned on 26,996
matches (July 2023 to June 2025), tested on 20,319 later ones in 48 leagues and cups: in every 10-point band from 10% to 90%, each kind
of bet landed within 2 points of the chance given. Single leagues can be further off (up to 7 points for both teams to score).
Shots add very little once the score is known: twice the usual shots means about 12% more goals to come. A man more means about 49% more.

The page has two kinds of match. With live scores (ESPN), everything fills in and a live board star is marked and preselects its bet.
Without (Thailand, Indonesia, Malaysia, Emirates, Turkish Cup, lower Saudi divisions), started and coming matches are taken from the
nightly price list, or added on the page ahead of time with kickoff and three prices. A clock runs from the kickoff and goals and red
cards are one tap; they are kept in `live_typed.json` on Drive. The page downloads the price list itself when its copy is missing or
over 30 minutes old. You type the final score. Leagues outside the test need the 10%.

How accurate without live scores: learning on three quarters of the leagues and testing on the rest, with win prices only and a clock
3 minutes wrong, chances of a win, Double Chance and both teams scoring stayed within 2 points per band. A single league was off by up
to 10 points at worst. The clock itself, from 412 matches: real kickoff 1 minute after the listed one (up to 5), second half after
65 minutes (62 to 72).

Your own call is asked before the answer is shown. `live_checks.csv` on Drive keeps both, and the price you typed, so the
two can be compared by win rate and profit, skipped bets included. No past live prices exist, so **profit is not tested**.

## Tickets
After the football-first list: the likeliest bets (60%+) for each group of kickoffs in India time, early (before 19:00), mid (19:00 to 22:30) and late,
to place at the price shown. The single is the main ticket. The likeliest double of the day is an extra, and its treble is for fun money. Three legs at most, one bet per match, likeliest bet type at 1.17 or
higher (Surya's limit); goals only if nothing else fits. The page names a price each leg may still drop to
(94% of a break-even price). Legs are logged as `likely`, apart from `pick` and `lean`, and the paper doubles and trebles are built from
them. Leagues without a free score feed are shown but not logged, so paper tickets can differ from the page there.

The price rule for a leg is 96% of a break-even price, where a BET needs 100% (or 102%). Tested on 26,527 matches (2019-26, Bet365 win prices;
Double Chance and Draw No Bet prices worked out from them; no BTTS or goals), profit per ₹100 with won in brackets:

| Lowest price allowed | Single | Double | Treble |
|---|---|---|---|
| Any | -2.3 ±1.7 (81%) | -4.8 ±2.7 (64%) | -10.8 ±3.6 (49%) |
| 94% | -2.0 ±1.7 (80%) | -5.4 ±2.8 (63%) | -8.5 ±3.8 (49%) |
| **96%** | -2.5 ±2.0 (78%) | -3.1 ±3.4 (60%) | -7.1 ±5.2 (44%) |
| 97% | -2.8 ±2.4 (75%) | +2.1 ±4.5 (60%) | 0.0 ±7.6 (44%) |

A match where the two bookmakers disagree on any bet gives no leg. A returned stake counts as won here. 97% leaves a third fewer doubles, and the gap to 96% is within luck.

**Keep for live:** a favourite under 1.17 gives no leg. It goes on a separate list with the lowest live prices for a win at 0-0 (minute 30 and
half-time) and for win or draw and a win at 0-1 (minute 30), each 3% above break-even by `live_model.py` and never under 1.17. Profit is not tested.

## Leagues
- Core (modelled): E0 D1 SP1 I1 F1 E1 D2 N1 P1 T1
- Extra (no model; radar and Pinnacle price check): UCL UEL SC0 B1 JPN AUS KSA EFL CDR CIT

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

Colab: open [AI_DAFA.ipynb](https://colab.research.google.com/github/suryatejacr7/quantpitch-engine/blob/main/AI_DAFA.ipynb)
and run cells 1 to 5. It reads the odds the daily job in quantpitch-ledger saved and uses no credits. Don't save it to GitHub; if it happens,
`.github/workflows/notebook.yml` puts the newest copy back.
`sync.py` copies the newest code to Drive first. It backs up files you edited there, and it sends edits
to a separate branch, so an old copy on Drive can't overwrite newer code.

## Commands
    python paper.py signals                      # 10 core leagues + UCL UEL SC0 B1, fixtures in 36h
    python paper.py signals --leagues E0,SP1 --hours 12
    python paper.py signals --extra              # every league: adds JPN AUS KSA EFL CDR CIT
    python paper.py close                        # within 45 min of kickoffs
    python paper.py settle
    python paper.py report
    python paper.py merge --file other.csv       # fold another ledger in; settled rows win
    python paper.py alerts
    python paper.py log-live                     # lists alerts and prompts
    python paper.py log-live --id 3 --odds 1.85 --market dnb --score 0-1

## Live board with phone alerts
    python star_board.py --watch 60              # live board + verified section + notifications
    python star_board.py --watch 60 --verified-only
    python star_board.py --test                  # test notification
    python star_board.py --check-leagues         # which leagues publish live stats

Free: it reads ESPN and never calls The Odds API. `live_board.py` still runs on its own, with the same leagues.

Phone alerts: install the ntfy app, subscribe to a long made-up topic name, and set the same name as
`NTFY_TOPIC` (`setx NTFY_TOPIC "your-name"` on Windows, then open a new window). Anyone who knows the
name can read the alerts, so do not put it in this repository.

In Colab, save the name as a secret called `NTFY_TOPIC`; cell 5 of the notebook uses it. Alerts stop when
Colab disconnects, so keep the tab open.

A star is *verified* when its chance is at least 70% and it is still on at the next scan with the same score. The chance comes from `live_model.py` (`live_view.py`
passes it on): the price from before kickoff, minute, score, cards and shots. Before 24 Dec 2026 it treated every match as an even one. Compared on 7,845 stars
from July 2025 on, with a model that learned only from older matches:

| | Chance error (log loss) | Stars at 70%+ | Of those, won |
|---|---|---|---|
| Before | 0.620 | 1,419 | 81% |
| Now | 0.582 | 2,162 | 83% |

Stars the old way verified and the new one doesn't won 64%. A star without a price from before kickoff (about 4% of matches) is shown but never verified. The lowest
price is the same as in Quick live check. "Also likely" names other bet types at 70% or more on that match.

`live_prices_steady.csv` keeps DraftKings' live price for each alert once the score has stood for 45 seconds and the price has moved since, where ESPN shows one, and `--audit` turns finished alerts into money per ₹100.
Past live prices don't exist, so profit is unknown until about 200 of these have finished.

**Favourite behind** (`comeback.py`): when a strong favourite (62%+ to win before kickoff) is one goal
behind up to minute 70, `star_board.py` shows and sends the lowest live price worth taking for win or draw,
win, and scoring again. It covers every match on the board that has a price from before kickoff, listed by us or not. `paper.py today` prints the
same prices ahead of kickoff, also for cups ESPN does not carry (Turkish Cup, Emperor Cup, Saudi Super Cup).

### UAE leagues (`small_board.py`)
    python small_board.py --check                # can the scores be read, matches today

ESPN has no live scores for the UAE. `star_board.py --watch` also follows its Pro League and Division 1 and sends two alerts:
FAVOURITE BEHIND (as above) and BOTH TO SCORE (one team has scored, the other still does with a chance of 70% or more, up to minute 75).
The live board and its star rules are unchanged. Alerts and results are kept in `small_alerts.csv`.

Scores come from the UAE FA's own site, free, every scan. It gives no minute, so the clock is worked out from the kickoff. Team strength comes from
the nightly price list, else from this season's results. Algeria, Vietnam, Egypt and similar have no source: use Quick live check by hand.

Tested at half time on 175 UAE league matches of this season (top three divisions), with strength from earlier results only. One team ahead 1-0:
both scored in 68%, said 64% (62 matches). A 50%+ favourite one behind: scored again in all 16, avoided defeat in 13 (said 55%), won 5.
The BOTH TO SCORE alert alone came in 3 of 6 times. Small samples from one country and no prices, so **profit is not tested**.

## Reading the output
- **Min odds (+3% EV)**: 3% above the value implied by Pinnacle's margin-free price. It is a price
  threshold, not proof of an edge. DNB and 1X/X2 are thresholds derived from 1X2, not quoted odds.
- **WHAT TO DO**: one verdict per match over win, Draw No Bet, BTTS, Double Chance and goal lines. Goals
  are the last choice: they are shown first only when no other type fits. The rules are those of
  the daily picks above (BET, LEAN, SKIP). Draw No Bet and Double Chance use
  Pinnacle's 1X2. BTTS uses Pinnacle's price, or an estimate that never makes a BET. `signals` logs
  the best passing pick of each bet type per match (up to 10 units a day per type), and `report` shows results by
  bet type. Refunds and half wins or losses are settled on the 90-minute score. There is no closing price for BTTS
  or for goal lines other than 2.5.
- **Radar tags**: fixed rules on live stats, never backtested. Window 30'-75' by match clock.
  DOMINANT_FAVORITE = top 5 rating, at least 0.25 above the opponent, level or 0-1 down, on top in
  shots on target and corners. Needs `ratings_cache.json` (written by `signals`).

- **Board**: H/D/A %, O2.5 and TOP LEAN are market prices without margin while the model weight is 0%.
  xG, BTTS and `model` come from the model alone. The `model` track is not logged at 0% weight,
  because it would repeat the `line` bets.

## Settlement
- Core leagues: football-data.co.uk results.
- Anything still open: free ESPN scores, then the source that priced the bet, last 3 days only
  (The Odds API: 2 credits per league. OddsPapi: 1 request per match).
  A cup tie that goes to extra time or penalties is settled on its 90-minute score.
- Closing price (CLV): Pinnacle closing from football-data, or the market-average closing when that is
  missing (all of 2026-27). Free, core leagues only. `close` is optional and costs credits.
- Live: ESPN full-time score. A "next goal" row where both teams scored later needs
  `log-live --mark N --result won|lost`.

## Second odds source (optional)
Set `ODDS_API_KEY_2` to an OddsPapi key (oddspapi.io, free: 250 pre-match requests a month) and `signals`:
- takes Pinnacle and **Dafabet** prices from OddsPapi, so a `line` bet is one Dafabet itself offers;
- covers every league, plus Indonesia (`IDN`), Brazil (`BRA`), and the cups `KSC` (Saudi King's Cup),
  `SSC` (Saudi Super Cup), `JEC` (Emperor Cup) and `TKC` (Turkish Cup);
- covers leagues with afternoon and evening kickoffs in India: `THA`, `MYS`, `UAE`, `AUSW` (A-League Women), `IND` (ISL),
  `IND2` (I-League), `ACL`, `ACL2` and `ASC` (AFC Champions League Elite and Two, Asian Cup). Iran and Vietnam were
  left out because Pinnacle had no prices for them, so there is nothing to compare Dafabet with;
- also saves Dafabet's Asian Handicap -0.5, 0 and +0.5 from the same answers. They are the same bets as the win, Draw No Bet and
  Double Chance, so the picks use whichever pays more and say how to place it;
- asks The Odds API only for leagues OddsPapi could not price.

One run costs 1 request, plus 2 per 5 leagues playing. It stops by itself before the monthly limit.
Without the key, everything works as before.

## Quota
Fixture check is free (ESPN, with the Odds API events list as backup). Each league with fixtures
costs 2 credits for `signals` and 2 for `close`. All 10 core at once is 20.

## Not tested against live services
football-data.co.uk, The Odds API, ESPN and Colab were unreachable where this was built. Tested with
mocks. On the first run check the fixture list and any unknown team names (add them to `teams.json`).
