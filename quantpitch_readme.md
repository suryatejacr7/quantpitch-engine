# QuantPitch — Football Market-Efficiency & Real-Time Telemetry Engine

**QuantPitch** is a Python quantitative analytics and real-time event-processing pipeline covering **16 international football leagues**. It combines time-decayed statistical modeling (Dixon-Coles Poisson), sharp no-vig market consensus benchmarking, and sub-second live telemetry scanning to detect pricing inefficiencies and in-play momentum anomalies.

---

## Architecture Overview

```text
+-------------------------------------------------------------------------+
|                        DATA INGESTION LAYER                             |
|  • Historical Match & Shots-on-Target CSVs (10 Core Leagues)            |
|  • Sharp Market Odds API (No-Vig Consensus Pricing across 16 Leagues)   |
|  • Live Match Telemetry API (Sub-second Polling: SoT, Corners, Cards)   |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                       CORE ENGINE & GUARDRAILS                          |
|  • core.py: Time-decayed Dixon-Coles ratings (xi = 0.0019)              |
|  • teams.json: Cross-source entity resolution & name normalization      |
|  • paper.py: No-vig fair price calculator + 12% MAX_GAP circuit-breaker |
+------------------+-----------------------------------+------------------+
                   |                                   |
                   v                                   v
+----------------------------------+  +-----------------------------------+
|      PRE-MATCH PIPELINE          |  |        LIVE RADAR PIPELINE        |
|  • shortlist.py: Filters daily   |  |  • radar.py: Scans 16 leagues     |
|    24h slate into playable odds  |  |    in <1s for trailing dominance, |
|    zone (1.40–2.15) & live watch |  |    red-card edges, & open games   |
|  • Paper-trading ledger & CLV    |  |  • Sterile-possession trap filter |
+----------------------------------+  +-----------------------------------+
```

---

## Key Empirical Finding (13,586-Match Backtest)

Rather than assuming a statistical model can beat liquid markets out of the box, the engine was rigorously backtested across **13,586 historical matches**:

| Pricing Benchmark | Log-Loss (Lower is Better) | Optimal Ensemble Weight |
| :--- | :---: | :---: |
| **Sharp Market Consensus (No-Vig)** | **0.9751** | **100%** |
| **Time-Decayed Dixon-Coles Model** | 0.9929 | 0% |

### Engineering Pivot Based on Data
Because historical ratings inherently lag behind real-world information (transfers, injuries, tactical shifts), the backtest proved that pure historical modeling underperforms sharp market consensus. This drove three architectural decisions:
1. **Market-Anchored Fair Pricing:** Pre-match fair probabilities are anchored to sharp no-vig consensus, enforcing a strict minimum Expected Value (`+3% EV`) threshold to overcome market friction.
2. **Automated `MAX_GAP` Circuit-Breaker (`12%`):** Whenever the historical model diverges from sharp market consensus by more than 12%, the signal is automatically blocked and flagged for qualitative review (typically indicating major injury news or squad rotation).
3. **Shift to Live Telemetry:** Real-time match dynamics (Shots on Target differential, red cards, and halftime state) provide faster-moving signals than static pre-match lines.

---

## Repository Structure

```text
quantpitch-engine/
├── README.md               # Architecture, backtest findings, and usage
├── DEVLOG.md               # Chronological engineering log & bug fixes
├── .gitignore              # Excludes secrets, caches, and personal logs
├── .env.example            # API key template
├── requirements.txt        # Python dependencies
├── src/
│   ├── core.py             # Dixon-Coles model, time-decay, league configs
│   ├── radar.py            # Live telemetry scanner & anomaly detection
│   ├── paper.py            # CLI entrypoint, no-vig pricing, paper ledger
│   ├── shortlist.py        # Automated 24h slate filter
│   └── teams.json          # Entity resolution map across data providers
└── tests/
    └── test_paperbook.py   # 15 automated unit tests
```

---

## Quickstart & CLI Usage

### 1. Setup
```bash
git clone https://gitlab.com/<your-username>/quantpitch-engine.git
cd quantpitch-engine
pip install -r requirements.txt
cp .env.example .env
# Add your ODDS_API_KEY to .env
```

### 2. Run Automated Tests
```bash
python tests/test_paperbook.py
```

### 3. Generate Daily Pre-Match Shortlist (24h Window)
```bash
python src/shortlist.py 24
```
Outputs two clean tiers:
* **Playable Pre-Match Shortlist (`1.40–2.15`):** Ranked high-conviction fixtures with no-vig price targets.
* **Live Watchlist (`<1.40`):** Heavy favorites skipped pre-match and routed to the live radar.

### 4. Run Sub-Second Live Telemetry Radar
```bash
python src/paper.py alerts
```
Polls all 16 leagues in `<1s` and triggers structured alerts (`DOMINANT_FAVORITE`, `TRAILING_PRESSURE`, `RED_CARD_EDGE`, `OPEN_GAME`) while filtering out `STERILE_POSSESSION` traps.

---

## AI-Augmented Development Workflow
This project was built using an AI-assisted engineering workflow (**Claude** & **Gemini**) under human architectural direction:
* **Architecture & Prototyping:** Rapid iteration on Dixon-Coles calibration, no-vig math, and modular CLI design.
* **Validation & Testing:** Automated generation and verification of a 15-case unit test suite (`test_paperbook.py`).
* **Qualitative Synthesis:** Structured pre-match lineup and injury auditing paired with quantitative pricing guardrails.

---

## Disclaimer
This repository is an educational quantitative modeling and data-engineering project built for market-efficiency research and paper-trading simulation. It is not financial or betting advice.