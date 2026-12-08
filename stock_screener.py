"""
Static 1-week sector/news + fundamentals + technicals stock screener (NSE).

New in this version
-------------------
1. Disk caching  : news (2h), prices (6h / 24h), fundamentals (3 days). Failed/empty
                   fetches are never cached.  --refresh forces re-fetch, --no-cache disables.
2. Wilder RSI    : RSI(14) with Wilder smoothing (matches TradingView / most charting tools).
3. Backtest mode : replays the SAME technical scoring/entry/stop/target logic on history
                   with no look-ahead.  Run:  python stock_screener.py --backtest

Usage
-----
  python stock_screener.py                       # live screen
  python stock_screener.py --refresh             # live screen, ignore cache
  python stock_screener.py --backtest            # 5y technical backtest, threshold sweep
  python stock_screener.py --backtest --bt-years 3 --hold 15 --min-scores 0,60,75

Backtest limitations (read these): news/government sentiment and point-in-time fundamentals
are NOT backtested (no historical headlines / yfinance only gives current fundamentals), so it
tests the technical leg only. The stock list is today's universe -> survivorship bias.
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ==============================================================================
# 1. STATIC CONFIGURATION
# ==============================================================================
CONFIG = {
    "lookback_days": 7,
    "top_n_sectors": 3,
    "min_roe": 10.0,
    "min_roce": 12.0,
    "max_pe": 95.0,
    "rsi_period": 14,
    "weights": {
        "technicals": 0.40,   # RSI(14), MACD, 50/200 DMA, price action, volume
        "fundamentals": 0.25, # ROE %, ROCE %, P/E
        "sector_1w_news": 0.20,
        "gov_policy_news": 0.15,
    },
    "cache": {
        "dir": ".screener_cache",
        "news_ttl_h": 2,
        "price_ttl_h": 6,
        "price_ttl_long_h": 24,   # multi-year history used by the backtest
        "fund_ttl_h": 72,
    },
    "backtest": {
        "years": 5,
        "min_scores": [0, 50, 65, 80],  # 0 = baseline: take every setup, every day
        "max_hold_days": 20,
        "cost_bps": 20.0,               # round-trip costs + slippage, in basis points
        "warmup_bars": 200,             # needed for a valid 200 DMA
    },
}

SECTOR_UNIVERSE = {
    "Banking & Finance": {
        "sector_q": ["Indian banking sector RBI credit growth", "NBFC stocks NSE"],
        "gov_q": ["Ministry of Finance RBI banking policy India", "PIB finance banking regulation"],
        "stocks": {"HDFC Bank": "HDFCBANK", "ICICI Bank": "ICICIBANK", "Axis Bank": "AXISBANK", "Bajaj Finance": "BAJFINANCE"},
    },
    "IT & Software": {
        "sector_q": ["Indian IT sector deal wins earnings", "Nifty IT stocks"],
        "gov_q": ["MeitY Ministry of Electronics IT India policy", "PIB digital infrastructure data centre India"],
        "stocks": {"TCS": "TCS", "Infosys": "INFY", "HCL Technologies": "HCLTECH", "Wipro": "WIPRO"},
    },
    "Pharma & Healthcare": {
        "sector_q": ["Indian pharma USFDA exports", "healthcare stocks NSE"],
        "gov_q": ["Ministry of Health Pharmaceuticals India policy", "PIB pharma PLI healthcare India"],
        "stocks": {"Sun Pharma": "SUNPHARMA", "Cipla": "CIPLA", "Dr Reddy": "DRREDDY", "Apollo Hospitals": "APOLLOHOSP"},
    },
    "Auto & Mobility": {
        "sector_q": ["Indian auto sales EV demand", "automobile stocks NSE"],
        "gov_q": ["Ministry of Heavy Industries EV auto policy India", "PIB auto PLI electric mobility India"],
        "stocks": {"Tata Motors": "TATAMOTORS", "Mahindra & Mahindra": "M&M", "Maruti Suzuki": "MARUTI", "Bajaj Auto": "BAJAJ-AUTO"},
    },
    "Energy & Infra": {
        "sector_q": ["India infrastructure capex order book", "energy power stocks NSE"],
        "gov_q": ["Ministry of Power Road Transport infrastructure India", "PIB renewable energy capex India"],
        "stocks": {"Reliance": "RELIANCE", "Larsen & Toubro": "LT", "NTPC": "NTPC", "Power Grid": "POWERGRID"},
    },
    "Defence & Aerospace": {
        "sector_q": ["Indian defence sector order book", "Nifty India Defence stocks"],
        "gov_q": ["Ministry of Defence procurement indigenisation India", "PIB defence order contract India"],
        "stocks": {
            "Hindustan Aeronautics": "HAL", "Bharat Electronics": "BEL", "Mazagon Dock Shipbuilders": "MAZDOCK",
            "Bharat Dynamics": "BDL", "Solar Industries": "SOLARINDS", "Data Patterns": "DATAPATTNS",
        },
    },
    "Metals & Mining": {
        "sector_q": ["Indian metal steel aluminium prices", "Nifty Metal stocks"],
        "gov_q": ["Ministry of Steel Mines India policy", "PIB steel mining duty safeguard India"],
        "stocks": {
            "Tata Steel": "TATASTEEL", "JSW Steel": "JSWSTEEL", "Hindalco Industries": "HINDALCO",
            "Hindustan Zinc": "HINDZINC", "Vedanta": "VEDL", "National Aluminium": "NATIONALUM",
        },
    },
    "Hotels & Tourism": {
        "sector_q": ["Indian hospitality hotel occupancy ARR", "tourism stocks NSE"],
        "gov_q": ["Ministry of Tourism hospitality India scheme", "PIB tourism infrastructure aviation India"],
        "stocks": {
            "Indian Hotels (Taj)": "INDHOTEL", "EIH (Oberoi)": "EIHOTEL", "Lemon Tree Hotels": "LEMONTREE",
            "Chalet Hotels": "CHALET", "IRCTC": "IRCTC", "Mahindra Holidays": "MHRIL",
        },
    },
    "Jewellery & Gems": {
        "sector_q": ["Indian gold jewellery demand wedding", "jewellery stocks NSE"],
        "gov_q": ["Ministry of Commerce gems jewellery gold duty India", "PIB gold hallmarking gems export India"],
        "stocks": {
            "Titan Company": "TITAN", "Kalyan Jewellers": "KALYANKJIL", "Senco Gold": "SENCO",
            "PN Gadgil Jewellers": "PNGJL", "Thangamayil Jewellery": "THANGAMAYL",
        },
    },
    "Heavy Engineering": {
        "sector_q": ["India capital goods heavy engineering order book", "engineering stocks NSE"],
        "gov_q": ["Ministry of Heavy Industries capital goods India", "PIB railways power engineering capex India"],
        "stocks": {
            "Cummins India": "CUMMINSIND", "ABB India": "ABB", "Siemens": "SIEMENS",
            "Thermax": "THERMAX", "Bharat Heavy Electricals": "BHEL", "CG Power & Industrial": "CGPOWER",
        },
    },
}

analyzer = SentimentIntensityAnalyzer()
analyzer.lexicon.update({
    "order win": 2.5, "bags order": 2.5, "defence order": 2.5, "dac approval": 2.5,
    "profit jumps": 2.5, "margin expansion": 2.0, "capex": 1.8, "pli": 1.8, "upgrade": 2.0,
    "breakout": 2.0, "occupancy": 1.8, "wedding demand": 2.0, "safeguard duty": 2.0,
    "sebi notice": -2.5, "penalty": -2.0, "downgrade": -2.0, "margin contraction": -2.0,
    "net loss": -2.5, "slowdown": -2.0, "duty hike": -2.0,
})

# ==============================================================================
# 2. DISK CACHE
# ==============================================================================
CACHE_STATE = {"enabled": True, "refresh": False}


def cached(key: str, ttl_hours: float, fetch_fn):
    """
    Return fetch_fn() with a pickle cache on disk.
    - Fresh cache hit (younger than ttl_hours) -> returned without calling fetch_fn.
    - None / empty results are never written, so transient failures don't stick.
    - If the fetch fails or comes back empty but a STALE cache exists, the stale copy is used.
    """
    if not CACHE_STATE["enabled"]:
        return fetch_fn()

    cache_dir = Path(CONFIG["cache"]["dir"])
    cache_dir.mkdir(exist_ok=True)
    path = cache_dir / (hashlib.md5(key.encode("utf-8")).hexdigest() + ".pkl")

    stale = None
    if path.exists():
        try:
            with path.open("rb") as f:
                stale = pickle.load(f)
            age_h = (time.time() - path.stat().st_mtime) / 3600.0
            if not CACHE_STATE["refresh"] and age_h < ttl_hours:
                return stale
        except Exception:
            stale = None

    try:
        value = fetch_fn()
    except Exception:
        value = None

    is_empty = value is None or (hasattr(value, "empty") and value.empty) or (isinstance(value, (list, dict)) and not value)
    if is_empty:
        return stale  # fall back to stale data rather than nothing

    try:
        with path.open("wb") as f:
            pickle.dump(value, f)
    except Exception:
        pass
    return value


# ==============================================================================
# 3. NEWS & SENTIMENT
# ==============================================================================
def is_within_last_week(entry: dict, days: int = 7) -> bool:
    """Returns True if RSS item is within the last N days; keeps undated items safely."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    for field in ("published", "updated"):
        raw_dt = entry.get(field)
        if raw_dt:
            try:
                dt = parsedate_to_datetime(raw_dt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt >= cutoff
            except Exception:
                pass
    return True


def _fetch_query_items(q: str, days: int) -> list[dict]:
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(url)
    out = []
    for entry in feed.entries[:12]:
        if not is_within_last_week(entry, days=days):
            continue
        title = entry.get("title", "").strip()
        if not title:
            continue
        score = round(analyzer.polarity_scores(title)["compound"], 3)
        out.append({"Title": title, "Score": score, "Published": entry.get("published", "Recent")})
    return out


def fetch_1w_headlines(queries: list[str], days: int = 7) -> list[dict]:
    items, seen = [], set()
    for q in queries:
        q_items = cached(f"news|{days}|{q}", CONFIG["cache"]["news_ttl_h"], lambda q=q: _fetch_query_items(q, days)) or []
        for it in q_items:
            if it["Title"] in seen:
                continue
            seen.add(it["Title"])
            items.append(it)
    items.sort(key=lambda x: x["Title"])  # deterministic order across re-runs
    return items


def analyze_1w_sectors_and_gov() -> tuple[pd.DataFrame, pd.DataFrame]:
    sector_summary, gov_rows = [], []

    for sector, cfg in SECTOR_UNIVERSE.items():
        s_items = fetch_1w_headlines(cfg["sector_q"], days=CONFIG["lookback_days"])
        g_items = fetch_1w_headlines(cfg["gov_q"], days=CONFIG["lookback_days"])

        s_avg = round(float(np.mean([x["Score"] for x in s_items])), 3) if s_items else 0.0
        g_avg = round(float(np.mean([x["Score"] for x in g_items])), 3) if g_items else 0.0

        # Static 1-week sector score (0-100): 60% 1W sector sentiment + 40% 1W headline breadth
        s_sent_100 = float(np.clip((s_avg + 1.0) * 50.0, 0.0, 100.0))
        s_vel_100 = float(np.clip((len(s_items) / 15.0) * 100.0, 0.0, 100.0))
        sec_score = round(0.60 * s_sent_100 + 0.40 * s_vel_100, 2)
        g_score = round(float(np.clip((g_avg + 1.0) * 50.0, 0.0, 100.0)), 2)

        sector_summary.append({
            "Sector": sector,
            "1W Sector News": len(s_items),
            "1W Sector Sent": s_avg,
            "1W Sector Score": sec_score,
            "1W Gov News": len(g_items),
            "1W Gov Sent": g_avg,
            "1W Gov Score": g_score,
            "Top 1W Headline": s_items[0]["Title"] if s_items else "No 1W headline",
            "Top 1W Gov Update": g_items[0]["Title"] if g_items else "No 1W govt update",
        })
        for g in g_items[:3]:
            gov_rows.append({"Sector": sector, "Gov Score": g["Score"], "Headline": g["Title"], "Published": g["Published"]})

    sec_df = (
        pd.DataFrame(sector_summary)
        .sort_values(by=["1W Sector Score", "1W Gov Score", "Sector"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    gov_df = pd.DataFrame(gov_rows)
    if not gov_df.empty:
        gov_df = gov_df.sort_values(by=["Sector", "Gov Score", "Headline"], ascending=[True, False, True]).reset_index(drop=True)
    return sec_df, gov_df


# ==============================================================================
# 4. FUNDAMENTALS (cached)
# ==============================================================================
def _fetch_fundamentals_raw(ticker: str) -> dict | None:
    tk = yf.Ticker(f"{ticker}.NS")
    info = tk.info or {}
    roe = round(info["returnOnEquity"] * 100, 1) if info.get("returnOnEquity") is not None else None
    roce = None
    try:
        inc, bs = tk.income_stmt, tk.balance_sheet
        if inc is not None and not inc.empty and bs is not None and not bs.empty:
            ebit = next((inc.loc[k].dropna().iloc[0] for k in ["EBIT", "Operating Income"] if k in inc.index), None)
            tot_a = bs.loc["Total Assets"].dropna().iloc[0] if "Total Assets" in bs.index else None
            curr_l = next((bs.loc[k].dropna().iloc[0] for k in ["Current Liabilities", "Total Current Liabilities"] if k in bs.index), None)
            if ebit is not None and tot_a is not None and curr_l is not None and (tot_a - curr_l) > 0:
                roce = round((float(ebit) / float(tot_a - curr_l)) * 100, 1)
    except Exception:
        pass
    pe = round(float(info["trailingPE"]), 1) if info.get("trailingPE") else None
    result = {"ROE %": roe, "ROCE %": roce, "P/E": pe}
    # all-None means the call was throttled / empty: return None so it is NOT cached
    return result if any(v is not None for v in result.values()) else None


def fetch_fundamentals(ticker: str) -> dict:
    res = cached(f"fund|{ticker}", CONFIG["cache"]["fund_ttl_h"], lambda: _fetch_fundamentals_raw(ticker))
    return res or {"ROE %": None, "ROCE %": None, "P/E": None}


# ==============================================================================
# 5. PRICES & TECHNICALS
# ==============================================================================
def _download_prices(ticker: str, period: str) -> pd.DataFrame | None:
    raw = yf.download(f"{ticker}.NS", period=period, interval="1d", auto_adjust=True, progress=False)
    time.sleep(0.25)  # polite pacing; only runs on a real network call
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return raw[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()


def get_prices(ticker: str, period: str = "1y") -> pd.DataFrame | None:
    ttl = CONFIG["cache"]["price_ttl_long_h"] if period not in ("1y", "6mo", "3mo") else CONFIG["cache"]["price_ttl_h"]
    return cached(f"px|{ticker}|{period}", ttl, lambda: _download_prices(ticker, period))


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI with Wilder's smoothing (EMA with alpha = 1/period), as used by TradingView etc."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain > 0.0), 100.0)   # only up-moves -> 100
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain == 0.0), 50.0)   # flat -> neutral
    return rsi


def compute_indicators(df: pd.DataFrame, strict_dma200: bool = False) -> pd.DataFrame:
    """
    Vectorised indicators, tech score, setup and trade levels for EVERY bar.
    Every value at bar t uses only data up to and including bar t (rolling windows over
    prior bars are shifted by 1), so the same function powers both the live screen
    (last row) and the backtest (all rows) with no look-ahead.
    """
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]

    rsi = wilder_rsi(close, CONFIG["rsi_period"])

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    hist = macd - macd_sig
    macd_bull = (macd > macd_sig) & (hist >= hist.shift(1))

    dma50 = close.rolling(50).mean()
    dma200 = close.rolling(200).mean()
    if not strict_dma200:
        dma200 = dma200.fillna(dma50)  # live screen: fall back when <200 bars

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    high20 = high.shift(1).rolling(20).max()
    low20 = low.shift(1).rolling(20).min()
    high60 = high.shift(1).rolling(60).max()
    vol_ratio = vol / vol.shift(1).rolling(20).mean().clip(lower=1.0)

    above50 = close > dma50
    above200 = close > dma200
    near_bo = close >= high20 * 0.99

    rsi_pts = np.where((rsi >= 45) & (rsi <= 68), 15.0, np.where(rsi > 68, 5.0, 0.0))
    tech_score = (
        25.0 * above50.astype(float)
        + 20.0 * above200.astype(float)
        + 25.0 * macd_bull.astype(float)
        + rsi_pts
        + 15.0 * (near_bo & (vol_ratio >= 1.1)).astype(float)
    )

    is_breakout = near_bo & macd_bull
    is_pullback = (~is_breakout) & above50 & (rsi <= 62)
    setup = np.select([is_breakout, is_pullback], ["Breakout", "Pullback"], default="Support")

    e_low = np.select(
        [is_breakout, is_pullback],
        [close - 0.25 * atr, np.maximum(dma50, close - 0.5 * atr) - 0.25 * atr],
        default=np.maximum(low20, close - atr),
    )
    e_high = np.select([is_breakout, is_pullback], [close + 0.35 * atr, close], default=close)

    e_low = np.minimum(e_low, e_high)  # guard: price below its 20d low made the zone inverted
    entry_mid = (e_low + e_high) / 2.0
    stop = np.minimum(low20 - 0.5 * atr, entry_mid - 1.5 * atr)
    risk = np.maximum(entry_mid - stop, atr)
    t2 = entry_mid + 3.0 * risk
    t1 = np.minimum(np.maximum(entry_mid + 2.0 * risk, high60), t2)  # cap so T1 never exceeds T2

    out = pd.DataFrame({
        "Close": close, "RSI": rsi, "MACD Bull": macd_bull, "Vol Ratio": vol_ratio, "ATR": atr,
        "DMA50": dma50, "DMA200": dma200, "Low20": low20, "High60": high60,
        "Tech Score": tech_score, "Setup": setup,
        "E Low": e_low, "E High": e_high, "Stop": stop, "T1": t1, "T2": t2,
    }, index=df.index)

    if strict_dma200:
        out.loc[dma200.isna(), "Tech Score"] = np.nan
    return out


def compute_tech_and_levels(ticker: str) -> dict | None:
    try:
        df = get_prices(ticker, "1y")
        if df is None or len(df) < 70:
            return None
        row = compute_indicators(df).iloc[-1]
        if row[["RSI", "ATR", "DMA50", "Low20", "High60", "Stop"]].isna().any():
            return None
        return {
            "Price (₹)": round(float(row["Close"]), 2),
            "RSI (14)": round(float(row["RSI"]), 1),
            "MACD Bull": bool(row["MACD Bull"]),
            "Vol Ratio": round(float(row["Vol Ratio"]), 2),
            "Setup": str(row["Setup"]),
            "Entry Zone": f"₹{round(float(row['E Low']), 2)}-₹{round(float(row['E High']), 2)}",
            "Stop Loss": f"₹{round(float(row['Stop']), 2)}",
            "Exit T1 / T2": f"₹{round(float(row['T1']), 2)} / ₹{round(float(row['T2']), 2)}",
            "Tech Score": float(row["Tech Score"]),
        }
    except Exception:
        return None


# ==============================================================================
# 6. LIVE SCREEN
# ==============================================================================
def run_static_analysis():
    w = CONFIG["weights"]
    sec_df, gov_df = analyze_1w_sectors_and_gov()

    print("=== LAST 1-WEEK SECTOR & GOVERNMENT POLICY ANALYSIS ===")
    print(sec_df[["Sector", "1W Sector News", "1W Sector Sent", "1W Sector Score", "1W Gov News", "1W Gov Sent", "1W Gov Score"]].to_string(index=False))

    print("\n=== LAST 1-WEEK GOVERNMENT & MINISTRY UPDATES ===")
    if gov_df.empty:
        print("No 1-week government headlines matched.")
    else:
        print(gov_df.head(15).to_string(index=False))

    candidates = []
    for _, s_row in sec_df.head(CONFIG["top_n_sectors"]).iterrows():
        sector = s_row["Sector"]
        sec_score = float(s_row["1W Sector Score"])
        gov_score = float(s_row["1W Gov Score"])

        for comp, tk in SECTOR_UNIVERSE[sector]["stocks"].items():
            clean_tk = tk.strip().upper()
            fund = fetch_fundamentals(clean_tk)
            tech = compute_tech_and_levels(clean_tk)
            if not tech:
                continue

            roe, roce, pe = fund["ROE %"], fund["ROCE %"], fund["P/E"]
            if roe is not None and roe < CONFIG["min_roe"]:
                continue
            if roce is not None and roce < CONFIG["min_roce"]:
                continue
            if CONFIG["max_pe"] > 0 and pe is not None and pe > CONFIG["max_pe"]:
                continue

            f_score = 50.0
            if roe is not None and roe >= 18: f_score += 20
            if roce is not None and roce >= 20: f_score += 20
            if pe is not None and pe <= 40: f_score += 10

            static_score = round(
                w["technicals"] * tech["Tech Score"]
                + w["fundamentals"] * min(f_score, 100.0)
                + w["sector_1w_news"] * sec_score
                + w["gov_policy_news"] * gov_score,
                2,
            )

            reasons = [
                f"1W {sector} score {sec_score}",
                f"1W Gov policy score {gov_score}",
                f"RSI {tech['RSI (14)']} ({tech['Setup']})",
                f"ROE {roe}% / ROCE {roce}% / PE {pe}",
            ]
            if tech["MACD Bull"]:
                reasons.append("MACD bullish")

            candidates.append({
                "Ticker": clean_tk, "Company": comp, "Sector": sector,
                "Static Score": static_score, "Price (₹)": tech["Price (₹)"],
                "Entry Zone": tech["Entry Zone"], "Stop Loss": tech["Stop Loss"],
                "Exit T1 / T2": tech["Exit T1 / T2"], "ROE %": roe, "ROCE %": roce,
                "P/E": pe, "Backing": " | ".join(reasons),
            })

    if not candidates:
        print("\nNo stocks passed the static filters.")
        return

    res_df = pd.DataFrame(candidates).sort_values(by=["Static Score", "Ticker"], ascending=[False, True]).reset_index(drop=True)
    print("\n=== STATIC RANKED PICKS (1W SECTOR + GOV + FUNDAMENTALS + TECHNICALS) ===")
    print(res_df[["Ticker", "Sector", "Static Score", "Price (₹)", "Entry Zone", "Stop Loss", "Exit T1 / T2", "ROE %", "ROCE %", "P/E"]].to_string(index=False))

    best = res_df.iloc[0]
    print("\n=== TOP STATIC PICK ===")
    print(f"{best['Company']} ({best['Ticker']}) | Sector: {best['Sector']} | Score: {best['Static Score']}")
    print(f"Price: ₹{best['Price (₹)']} | Entry: {best['Entry Zone']} | SL: {best['Stop Loss']} | Exits: {best['Exit T1 / T2']}")
    print(f"Why Suggested: {best['Backing']}")
    res_df.to_csv("static_1w_stock_picks.csv", index=False)


# ==============================================================================
# 7. BACKTEST (technical leg only)
# ==============================================================================
def simulate_trades(ticker: str, df: pd.DataFrame, sig: pd.DataFrame, min_score: float,
                    max_hold: int, cost_bps: float, warmup: int) -> list[dict]:
    """
    Rules (all decided using data available at the signal bar's close):
      - Signal on bar i if Tech Score >= min_score.
      - Entry at the NEXT bar's open (i+1); skipped if it gaps above the entry zone high
        or opens at/below the stop.
      - Exit: stop (gap-aware) -> target T1 (gap-aware) -> time exit at close after max_hold bars.
      - If stop and target are both touched in one bar, the stop is assumed hit first (conservative).
      - One open position per ticker at a time. Costs are deducted from every trade.
    """
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    score = sig["Tech Score"].to_numpy(float).copy()
    score[:warmup] = np.nan
    e_high = sig["E High"].to_numpy(float)
    stop = sig["Stop"].to_numpy(float)
    t1 = sig["T1"].to_numpy(float)
    setup = sig["Setup"].to_numpy()
    dates = df.index
    n = len(df)
    cost = cost_bps / 10_000.0

    trades, i = [], 0
    while i < n - 2:
        if not (score[i] >= min_score) or np.isnan(stop[i]) or np.isnan(t1[i]) or np.isnan(e_high[i]):
            i += 1
            continue
        k = i + 1
        entry = o[k]
        if entry > e_high[i] or entry <= stop[i]:
            i += 1
            continue

        last = min(k + max_hold - 1, n - 1)
        exit_px, exit_idx, reason = c[last], last, "time"
        for j in range(k, last + 1):
            if l[j] <= stop[i]:
                exit_px, exit_idx, reason = min(o[j], stop[i]), j, "stop"
                break
            if h[j] >= t1[i]:
                exit_px, exit_idx, reason = max(o[j], t1[i]), j, "target"
                break

        risk = entry - stop[i]
        trades.append({
            "Ticker": ticker, "Setup": setup[i], "Signal Date": dates[i], "Entry Date": dates[k],
            "Exit Date": dates[exit_idx], "Entry": entry, "Stop": stop[i], "Target": t1[i], "Exit": exit_px,
            "Reason": reason, "Bars Held": exit_idx - k + 1, "Tech Score": score[i],
            "Return": exit_px / entry - 1.0 - cost,
            "R": (exit_px - entry) / risk - cost * entry / risk,
        })
        i = exit_idx  # next signal can be taken from the exit bar's close
    return trades


def summarize_trades(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"Trades": 0}
    r = trades["Return"]
    wins, losses = r[r > 0], r[r <= 0]
    ordered = trades.sort_values("Exit Date")
    equity = (1.0 + ordered["Return"]).cumprod()  # sequential, equal-sized trades (approximate)
    max_dd = float((equity / equity.cummax() - 1.0).min())
    pf = float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else np.inf
    return {
        "Trades": int(len(trades)),
        "Win %": round(float((r > 0).mean() * 100), 1),
        "Avg Ret %": round(float(r.mean() * 100), 2),
        "Median Ret %": round(float(r.median() * 100), 2),
        "Avg R": round(float(trades["R"].mean()), 2),
        "Profit Factor": round(pf, 2),
        "Avg Bars": round(float(trades["Bars Held"].mean()), 1),
        "Max DD % (seq.)": round(max_dd * 100, 1),
        "Stop %": round(float((trades["Reason"] == "stop").mean() * 100), 1),
        "Target %": round(float((trades["Reason"] == "target").mean() * 100), 1),
        "Time %": round(float((trades["Reason"] == "time").mean() * 100), 1),
    }


def run_backtest(years: int, hold: int, min_scores: list[float], cost_bps: float):
    bt = CONFIG["backtest"]
    tickers = sorted({t.strip().upper() for s in SECTOR_UNIVERSE.values() for t in s["stocks"].values()})
    period = f"{years}y"
    print(f"=== TECHNICAL BACKTEST | {len(tickers)} tickers | {period} | hold<={hold}d | cost {cost_bps} bps round-trip ===")

    signals = {}
    for tk in tickers:
        df = get_prices(tk, period)
        if df is None or len(df) < bt["warmup_bars"] + 30:
            print(f"  skip {tk}: not enough data")
            continue
        signals[tk] = (df, compute_indicators(df, strict_dma200=True))
    if not signals:
        print("No price data available.")
        return

    all_trades, rows = [], []
    for ms in min_scores:
        trades = []
        for tk, (df, sig) in signals.items():
            trades += simulate_trades(tk, df, sig, ms, hold, cost_bps, bt["warmup_bars"])
        tdf = pd.DataFrame(trades)
        label = "baseline (any setup)" if ms == 0 else f"score >= {ms:g}"
        rows.append({"Filter": label, **summarize_trades(tdf)})
        if not tdf.empty:
            tdf.insert(0, "Min Score", ms)
            all_trades.append(tdf)

    print("\n--- Results by Tech Score threshold ---")
    print(pd.DataFrame(rows).to_string(index=False))

    if all_trades:
        full = pd.concat(all_trades, ignore_index=True)
        focus = full[full["Min Score"] == max(min_scores)]
        if not focus.empty:
            print(f"\n--- Score >= {max(min_scores):g}: by setup type ---")
            print(pd.DataFrame([{"Setup": s, **summarize_trades(g)} for s, g in focus.groupby("Setup")]).to_string(index=False))
            print(f"\n--- Score >= {max(min_scores):g}: by ticker ---")
            by_tk = pd.DataFrame([{"Ticker": t, **summarize_trades(g)} for t, g in focus.groupby("Ticker")])
            print(by_tk[["Ticker", "Trades", "Win %", "Avg Ret %", "Avg R"]].sort_values("Avg R", ascending=False).to_string(index=False))
        full.to_csv("backtest_trades.csv", index=False)
        print("\nSaved every simulated trade to backtest_trades.csv")

    print("\nCaveats: technical leg only (no historical news/fundamentals); survivorship bias from today's"
          "\nstock list; same-bar stop/target ties resolved as stop; thresholds are not tuned or out-of-sample.")


# ==============================================================================
# 8. CLI
# ==============================================================================
def main():
    p = argparse.ArgumentParser(description="NSE static stock screener with caching, Wilder RSI and backtest.")
    p.add_argument("--refresh", action="store_true", help="ignore cached data and re-fetch")
    p.add_argument("--no-cache", action="store_true", help="disable the disk cache entirely")
    p.add_argument("--backtest", action="store_true", help="run the technical backtest instead of the live screen")
    p.add_argument("--bt-years", type=int, default=CONFIG["backtest"]["years"], help="years of history for the backtest")
    p.add_argument("--hold", type=int, default=CONFIG["backtest"]["max_hold_days"], help="max holding period in bars")
    p.add_argument("--cost-bps", type=float, default=CONFIG["backtest"]["cost_bps"], help="round-trip cost in bps")
    p.add_argument("--min-scores", type=str, default=",".join(str(x) for x in CONFIG["backtest"]["min_scores"]),
                   help="comma-separated Tech Score thresholds to sweep (0 = baseline)")
    args = p.parse_args()

    CACHE_STATE["enabled"] = not args.no_cache
    CACHE_STATE["refresh"] = args.refresh

    if args.backtest:
        scores = sorted({float(x) for x in args.min_scores.split(",") if x.strip() != ""})
        run_backtest(args.bt_years, args.hold, scores, args.cost_bps)
    else:
        run_static_analysis()


if __name__ == "__main__":
    main()
