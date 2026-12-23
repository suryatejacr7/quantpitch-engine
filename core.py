"""Config, data loading, time-decayed Dixon-Coles model and market maths."""
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.special import gammaln

# code -> (The Odds API sport key, ESPN slug)
CORE = {  # modelled: history from football-data.co.uk
    "E0": ("soccer_epl", "eng.1"),
    "D1": ("soccer_germany_bundesliga", "ger.1"),
    "SP1": ("soccer_spain_la_liga", "esp.1"),
    "I1": ("soccer_italy_serie_a", "ita.1"),
    "F1": ("soccer_france_ligue_one", "fra.1"),
    "E1": ("soccer_efl_champ", "eng.2"),
    "D2": ("soccer_germany_bundesliga2", "ger.2"),
    "N1": ("soccer_netherlands_eredivisie", "ned.1"),
    "P1": ("soccer_portugal_primeira_liga", "por.1"),
    "T1": ("soccer_turkey_super_league", "tur.1"),
}
EXTRA = {  # no model: live radar + optional Pinnacle price check
    "UCL": ("soccer_uefa_champs_league", "uefa.champions"),
    "UEL": ("soccer_uefa_europa_league", "uefa.europa"),
    "SC0": ("soccer_spl", "sco.1"),
    "B1": ("soccer_belgium_first_div", "bel.1"),
    "JPN": ("soccer_japan_j_league", "jpn.1"),
    "AUS": ("soccer_australia_aleague", "aus.1"),
    "KSA": ("soccer_saudi_arabia_pro_league", "ksa.1"),
    "EFL": ("soccer_england_efl_cup", "eng.league_cup"),
    "CDR": ("soccer_spain_copa_del_rey", "esp.copa_del_rey"),
    "CIT": ("soccer_italy_coppa_italia", "ita.coppa_italia"),
}
LEAGUES = {**CORE, **EXTRA}
# Pre-match prices only, no model and no live radar. None = that source does not cover it.
ODDS_ONLY = {"IDN": (None, "idn.1"), "BRA": ("soccer_brazil_campeonato", "bra.1"),
             "KSC": (None, "ksa.kings.cup"),    # Saudi King's Cup
             "SSC": (None, None),               # Saudi Super Cup
             "JEC": (None, None),               # Emperor Cup, Japan
             "TKC": (None, None),               # Turkish Cup
             # Afternoon and evening kickoffs in India. Pinnacle and Dafabet price THA, MYS and UAE (seen Dec 2026).
             # On 23 Dec Pinnacle had AUSW but Dafabet did not yet; ISL and I-League start on 2 January.
             "THA": (None, None), "MYS": (None, None), "UAE": (None, None),      # Thailand, Malaysia, Emirates
             "AUSW": (None, "aus.w.1"), "IND": (None, "ind.1"), "IND2": (None, "ind.2"),
             "ACL": (None, "afc.champions"), "ACL2": (None, "afc.cup"), "ASC": (None, "afc.asian.cup")}
ODDS_LEAGUES = {**LEAGUES, **ODDS_ONLY}
# code -> OddsPapi tournament id (read from its /tournaments list, Dec 2026)
ODDSPAPI = {"E0": 17, "D1": 35, "SP1": 8, "I1": 23, "F1": 34, "E1": 18, "D2": 44, "N1": 37, "P1": 238, "T1": 52,
            "UCL": 7, "UEL": 679, "SC0": 36, "B1": 38, "JPN": 196, "AUS": 136, "KSA": 955,
            "EFL": 21, "CDR": 329, "CIT": 328, "IDN": 1015, "BRA": 325,
            "KSC": 2110, "SSC": 2296, "JEC": 323, "TKC": 96,
            "THA": 1032, "MYS": 1000, "UAE": 971, "AUSW": 1894, "IND": 1900, "IND2": 848,
            "ACL": 463, "ACL2": 668, "ASC": 246}
# Default odds fetch. The other extra leagues cost credits, so they need an explicit --extra.
PRIORITY = [*CORE, "UCL", "UEL", "SC0", "B1"]
# Both live boards: live scores, no odds and no credits. Never fetched by paper.py.
# Each was checked to publish shot stats (Dec 2026); a league without them can never give a star.
LIVE_LEAGUES = {
    **{code: slug for code, (_, slug) in LEAGUES.items()},
    "KSC": "ksa.kings.cup", "UECL": "uefa.europa.conf", "ACL": "afc.champions", "ACL2": "afc.cup",
    "BRA": "bra.1", "BRA2": "bra.2", "BRC": "bra.copa_do_brazil", "ARG": "arg.1", "MEX": "mex.1", "MLS": "usa.1",
    "LIB": "conmebol.libertadores", "SUD": "conmebol.sudamericana", "COL": "col.1", "CHI": "chi.1",
    "PER": "per.1", "ECU": "ecu.1", "IND": "ind.1", "CHN": "chn.1", "RSA": "rsa.1",
    "GRE": "gre.1", "RUS": "rus.1", "DEN": "den.1", "NOR": "nor.1", "SWE": "swe.1",
    "E2": "eng.3", "E3": "eng.4", "SP2": "esp.2", "I2": "ita.2", "F2": "fra.2", "N2": "ned.2",
    "FAC": "eng.fa", "DFB": "ger.dfb_pokal",
    "AUSW": "aus.w.1", "IND2": "ind.2", "ASC": "afc.asian.cup", "WSL": "eng.w.1",
}
# What the replay said about single leagues (Dec 2026). The other board leagues share the overall record.
STARS_FAILED = {"AUSW"}         # 8 of 28 stars won, an ordinary match lands about 14: never "verified"
STARS_UNTESTED = {"IND", "IND2", "ACL2", "KSA", "RSA"}      # ESPN has too little minute-by-minute data to replay
# Chosen on 2019-22 data of E0, E1, D2, N1, P1 only (see backtest.py --tune)
PARAMS = {"xi": 0.0019, "l2": 1.5, "l2_home": 40.0, "sot": 0.5}
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
GITHUB_CSV = ("https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/"
              "main/data/Matches.csv")
COLS = ["league", "date", "home", "away", "hg", "ag", "hst", "ast",
        "oh", "od", "oa", "oo", "ou", "ch", "cd", "ca", "co", "cu",
        "ach", "acd", "aca", "aco", "acu"]   # c* = Pinnacle closing, ac* = market-average closing

# ---------------------------------------------------------------- scores
def score_90(comp):
    """(home, away) after 90 minutes from an ESPN match summary's competition, or None if not finished.

    Bets settle on 90 minutes, so a cup tie that went on counts its first two periods only.
    """
    try:
        status = comp["status"]["type"]["name"]
        side = {c["homeAway"]: c for c in comp["competitors"]}
        if status in ("STATUS_FULL_TIME", "STATUS_FINAL"):
            return int(side["home"]["score"]), int(side["away"]["score"])
        if status in ("STATUS_FINAL_AET", "STATUS_FINAL_PEN"):
            first, second = ([int(side[k]["linescores"][i]["displayValue"]) for k in ("home", "away")] for i in (0, 1))
            return first[0] + second[0], first[1] + second[1]
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    return None

# ---------------------------------------------------------------- data
def _season_codes(first=2016, today=None):
    today = today or pd.Timestamp.today()
    last = today.year if today.month >= 7 else today.year - 1
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(first, last + 1)]

def _from_football_data(refresh=False):
    CACHE.mkdir(exist_ok=True)
    names = {"Date": "date", "HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag",
             "HST": "hst", "AST": "ast", "B365H": "oh", "B365D": "od", "B365A": "oa",
             "B365>2.5": "oo", "B365<2.5": "ou", "PSCH": "ch", "PSCD": "cd", "PSCA": "ca",
             "PC>2.5": "co", "PC<2.5": "cu", "AvgCH": "ach", "AvgCD": "acd", "AvgCA": "aca",
             "AvgC>2.5": "aco", "AvgC<2.5": "acu"}
    frames, codes = [], _season_codes()
    for lg in CORE:
        for s in codes:
            f = CACHE / f"{lg}_{s}.csv"
            if not f.exists() or (refresh and s == codes[-1]):
                r = requests.get(f"https://www.football-data.co.uk/mmz4281/{s}/{lg}.csv", timeout=30)
                if r.status_code == 404 and s == codes[-1]:
                    print(f"[!] {lg}: no {s} file published yet")
                    continue
                r.raise_for_status()
                f.write_bytes(r.content)
            d = pd.read_csv(io.BytesIO(f.read_bytes()), encoding="latin-1", on_bad_lines="skip")
            d = d.rename(columns=names).reindex(columns=COLS)
            d["league"] = lg
            d["date"] = pd.to_datetime(d["date"], dayfirst=True, format="mixed", errors="coerce")
            frames.append(d)
    return pd.concat(frames, ignore_index=True)

def _from_github(path=None):
    CACHE.mkdir(exist_ok=True)
    f = Path(path) if path else CACHE / "Matches.csv"
    if not f.exists():
        r = requests.get(GITHUB_CSV, timeout=120)
        r.raise_for_status()
        f.write_bytes(r.content)
    d = pd.read_csv(f, low_memory=False)
    d = d[d.Division.isin(CORE) & (d.MatchDate >= "2016-07-01")].rename(columns={
        "Division": "league", "MatchDate": "date", "HomeTeam": "home", "AwayTeam": "away",
        "FTHome": "hg", "FTAway": "ag", "HomeTarget": "hst", "AwayTarget": "ast",
        "OddHome": "oh", "OddDraw": "od", "OddAway": "oa", "Over25": "oo", "Under25": "ou"})
    d["date"] = pd.to_datetime(d["date"])
    return d.reindex(columns=COLS)

def load_matches(source="auto", path=None, refresh=False):
    """source: 'fd' (football-data.co.uk, has closing odds), 'github', or 'auto'."""
    if source == "github" or path:
        d = _from_github(path)
    elif source == "fd":
        d = _from_football_data(refresh)
    else:
        try:
            d = _from_football_data(refresh)
        except requests.RequestException as e:
            print(f"[!] football-data.co.uk unavailable ({e}). Using the GitHub snapshot, which may be stale.")
            d = _from_github()
    d = d.dropna(subset=["date", "home", "away", "hg", "ag"])
    d = d.sort_values("date").reset_index(drop=True)
    if d.empty:
        raise RuntimeError("No match data loaded")
    return d

# ---------------------------------------------------------------- model
class DixonColes:
    """Attack/defence ratings + league home edge + shrunk team-specific home edge,
    weighted by recency. Shots on target are blended into the goal target."""

    def __init__(self, xi=None, l2=None, l2_home=None, sot=None):
        self.xi = PARAMS["xi"] if xi is None else xi
        self.l2 = PARAMS["l2"] if l2 is None else l2
        self.l2_home = PARAMS["l2_home"] if l2_home is None else l2_home
        self.sot = PARAMS["sot"] if sot is None else sot

    def fit(self, d, asof, window_days=1100, warm=None):
        d = d[(d.date < asof) & (d.date >= asof - pd.Timedelta(days=window_days))]
        if len(d) < 100:
            raise ValueError("Not enough history")
        teams = sorted(set(d.home) | set(d.away))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h, a = d.home.map(idx).to_numpy(), d.away.map(idx).to_numpy()
        age = (asof - d.date).dt.days.to_numpy()
        w = np.exp(-self.xi * age)
        hg, ag = d.hg.to_numpy(float), d.ag.to_numpy(float)
        yh, ya = hg.copy(), ag.copy()
        have = (d.hst.notna() & d.ast.notna()).to_numpy()
        if self.sot and have.any():
            hst, ast = d.hst.to_numpy(float), d.ast.to_numpy(float)
            conv = (hg[have].sum() + ag[have].sum()) / max(1.0, hst[have].sum() + ast[have].sum())
            yh[have] = (1 - self.sot) * hg[have] + self.sot * conv * hst[have]
            ya[have] = (1 - self.sot) * ag[have] + self.sot * conv * ast[have]

        def nll(p):
            att, dfn, he = p[:n], p[n:2 * n], p[2 * n:3 * n]
            mu, home = p[-2], p[-1]
            eh = mu + home + he[h] + att[h] - dfn[a]
            ea = mu + att[a] - dfn[h]
            lh, la = np.exp(eh), np.exp(ea)
            val = np.sum(w * (lh - yh * eh + la - ya * ea))
            val += self.l2 * (att @ att + dfn @ dfn) + self.l2_home * (he @ he)
            gh, ga = w * (lh - yh), w * (la - ya)
            g = np.empty_like(p)
            g[:n] = np.bincount(h, gh, n) + np.bincount(a, ga, n) + 2 * self.l2 * att
            g[n:2 * n] = -np.bincount(a, gh, n) - np.bincount(h, ga, n) + 2 * self.l2 * dfn
            g[2 * n:3 * n] = np.bincount(h, gh, n) + 2 * self.l2_home * he
            g[-2] = gh.sum() + ga.sum()
            g[-1] = gh.sum()
            return val, g

        p0 = np.zeros(3 * n + 2)
        p0[-2], p0[-1] = 0.1, 0.25
        if warm is not None:
            for t, i in idx.items():
                if t in warm.idx:
                    j, m = warm.idx[t], len(warm.idx)
                    p0[i], p0[n + i], p0[2 * n + i] = warm.p[j], warm.p[m + j], warm.p[2 * m + j]
            p0[-2:] = warm.p[-2:]
        res = minimize(nll, p0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        if not res.success and np.abs(res.jac).max() > 0.1:
            raise RuntimeError(f"Model did not converge: {res.message}")
        self.idx, self.p = idx, res.x
        self.recent = pd.concat([d.home[age <= 400], d.away[age <= 400]]).value_counts().to_dict()

        # rho: low-score correction, fitted on the real scores with ratings fixed
        lh, la = self._rates(h, a)
        def rho_nll(r):
            tau = np.ones(len(d))
            for x, y, v in ((0, 0, 1 - lh * la * r), (0, 1, 1 + lh * r),
                            (1, 0, 1 + la * r), (1, 1, np.full(len(d), 1 - r))):
                m = (hg == x) & (ag == y)
                tau[m] = v[m]
            return -np.sum(w * np.log(np.clip(tau, 1e-9, None)))
        grid = np.linspace(-0.15, 0.10, 26)
        self.rho = float(grid[np.argmin([rho_nll(r) for r in grid])])
        return self

    def _rates(self, h, a):
        n, p = len(self.idx), self.p
        lh = np.exp(p[-2] + p[-1] + p[2 * n + h] + p[h] - p[n + a])
        la = np.exp(p[-2] + p[a] - p[n + h])
        return lh, la

    def to_dict(self):
        teams = sorted(self.idx, key=self.idx.get)
        return {"teams": teams, "p": [float(v) for v in self.p], "rho": self.rho,
                "recent": {t: int(n) for t, n in self.recent.items()}}

    def ready(self, home, away, min_recent=6):
        return all(self.recent.get(t, 0) >= min_recent for t in (home, away))

    def predict(self, home, away):
        lh, la = self._rates(self.idx[home], self.idx[away])
        return {**probs(lh, la, self.rho), "xg_h": float(lh), "xg_a": float(la)}

_K = np.arange(16)
_LOGF = gammaln(_K + 1)

def probs(lh, la, rho):
    ph = np.exp(_K * math.log(lh) - lh - _LOGF)
    pa = np.exp(_K * math.log(la) - la - _LOGF)
    m = np.outer(ph, pa)
    m[0, 0] *= 1 - lh * la * rho
    m[0, 1] *= 1 + lh * rho
    m[1, 0] *= 1 + la * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    m /= m.sum()
    total = _K[:, None] + _K[None, :]
    return {"H": float(np.tril(m, -1).sum()), "D": float(np.trace(m)), "A": float(np.triu(m, 1).sum()),
            "O": float(m[total >= 3].sum()), "U": float(m[total < 3].sum()),
            "BTTS": float(m[1:, 1:].sum())}

# ---------------------------------------------------------------- market maths
def devig(odds):
    """Power method: find k so that sum((1/odds)**k) == 1."""
    q = 1.0 / np.asarray(odds, float)
    if not np.all(np.isfinite(q)) or np.any(q <= 0) or np.any(q >= 1):
        return None
    lo, hi = 0.5, 2.0
    for _ in range(60):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if np.sum(q ** k) > 1 else (lo, k)
    p = q ** k
    return p / p.sum()

def blend(p_model, p_market, w):
    """Log pool with model weight w (0 = market only)."""
    p = np.asarray(p_market, float) ** (1 - w) * np.clip(p_model, 1e-9, 1) ** w
    return p / p.sum()

def ev(p_win, odds, p_push=0.0):
    """Expected profit per 1 unit staked. A push returns the stake."""
    return p_win * (odds - 1) - (1 - p_win - p_push)

def kelly(p_win, odds, p_push=0.0):
    p_loss = 1 - p_win - p_push
    b = odds - 1
    if b <= 0 or p_win + p_loss <= 0:
        return 0.0
    return max(0.0, (p_win * b - p_loss) / (b * (p_win + p_loss)))
