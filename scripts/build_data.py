"""
Build stock dashboard data for static GitHub Pages deployment.

Flow:
  1. Download fresh stock universe CSV (RS-ranked list)
  2. Filter the universe on AvgVol50, MarketCap and ETFs (see the MIN_* constants
     below); add supplemental tickers and apply industry overrides
  3. Batch-download 14 months of daily price history from yfinance in parallel
  4. Compute metrics per stock (stale/halted tickers and closes below MIN_PRICE
     are dropped; cached fundamentals.json is merged in if present)
  5. Write data/snapshot.json + data/industries.json

Run from repo root:
  python scripts/build_data.py [--out-dir data] [--csv-url URL] [--workers 10]

GitHub Actions:
  python scripts/build_data.py --out-dir data --csv-url "$CSV_URL"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
)
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_CSV_URL     = os.environ.get("CSV_URL", "")
INDUSTRIES_CSV_URL  = os.environ.get("INDUSTRIES_CSV_URL", "")
MIN_AVG_VOLUME  = 90_000     # AvgVol50 filter — anything below gets dropped
MIN_PRICE       = 1.0        # last close must be >= $1
MIN_MARKET_CAP  = 100_000_000  # MarketCap filter — anything below $100M gets dropped

# Stale / halted ticker detection — a ticker whose most recent bar is this many
# calendar days older than SPY's most recent bar is treated as not currently
# trading (halt, delisting, feed issue, etc.) and dropped. 4 calendar days
# covers a normal weekend gap plus a 1-day feed delay without much risk of
# false-flagging a ticker that's actually still trading normally.
STALE_MAX_CALENDAR_DAYS = 4

# HV1 (highest volume in 1 year) — lookback window and how many recent bars to scan for a print.
HV1_WINDOW        = 252   # prior sessions a bar must out-volume (strictly greater than the max)
HV1_LOOKBACK_BARS = 10    # hv1_age is null if the last print is older than this (ages 0..9)
GAP_LOOKBACK_BARS = 10    # gap_hist holds the true-gap % for this many most recent bars (index 0 = today)

# RS line (stock close / ^GSPC close) new-high recency. Same 252-bar window, tie rule (>=) and 0..9 age scale as
# new_52wk_high / hv1_age. RSNH_FFILL_LIMIT = max consecutive missing stock bars (vs the S&P calendar) that get filled.
RSNH_WINDOW        = 252
RSNH_LOOKBACK_BARS = 10
RSNH_FFILL_LIMIT   = 2

# New 1M / 3M / 6M highs - trading-day windows. A flag needs the FULL window of prior bars, so a
# recent IPO with a short history can never light up. Ties count (>=), matching new_52wk_high.
NEW_HIGH_WINDOWS = {"1m": 21, "3m": 63, "6m": 126}

# Industry trend sparkline — trailing window + sample count
SPARK_WINDOW = 63   # trading days ≈ 3 months, matches the existing `3m` field
SPARK_POINTS = 13   # evenly-spaced samples across the window (~weekly cadence)

# Industry ranking: stop one outlier stock from skewing an industry's average.
# Before an industry's vs-SPY returns (1M / 3M / 6M / 12M) are averaged, each stock's value is "soft capped" at
# these universe-wide percentiles of that same field: up to the cutoff a stock counts in full; past it, each extra
# point counts for only INDUSTRY_CLIP_CREDIT of a point (same on the downside, below the floor). So a stock up
# +370% still counts for more than one up +45%, but cannot take over the industry's average.
# The stock's own row is NOT changed; only its contribution to the industry average is limited.
# The capped averages feed the industry rank blend and the rs_1m / rs_3m / rs_6m columns. The raw avg_vs_spy*
# fields are still written, unchanged. (low, high) percentiles; set INDUSTRY_CLIP_PCT to None to turn it off.
# CREDIT: 0 = hard cap (nothing counts past the cutoff), 1 = no cap at all.
INDUSTRY_CLIP_PCT    = (5, 95)
INDUSTRY_CLIP_CREDIT = 0.15
INDUSTRY_CLIP_MIN_N  = 50    # a field needs at least this many stocks before its cutoffs are trusted (else no capping for it)

# Ticker suffixes that indicate ETFs/funds — drop these
ETF_SUFFIXES = ()  # yfinance universe shouldn't have ETFs, but just in case

# Industries removed from the universe entirely (lower-case; matched against each ticker's FINAL industry,
# i.e. its industry_overrides.csv value if it has one, otherwise the CSV's Industry)
EXCLUDED_INDUSTRIES = {"shell companies"}

# Columns to pass through from CSV into snapshot as-is (if present)
CSV_PASSTHROUGH = [
    "Rank", "Percentile",
    "MarketCap", "PctFrom52WkHigh", "AvgVol50",
]

# MA combos for Dist/MA column (matches ETF dashboard)
DIST_MA_COMBOS = [
    ("SMA", 5), ("SMA", 8), ("SMA", 10), ("SMA", 21), ("SMA", 50), ("SMA", 65), ("SMA", 150), ("SMA", 200),
    ("EMA", 5), ("EMA", 8), ("EMA", 10), ("EMA", 21), ("EMA", 50), ("EMA", 65), ("EMA", 150), ("EMA", 200),
]

# Market-page breadth cards (market.js renderMarketMA) show a hover comparison vs earlier days.
# BREADTH_MAS must match the four cards there; BREADTH_LOOKBACKS are trading bars back (1 = prior day,
# 5 = one week, same convention as the 1W return above).
BREADTH_MAS       = [("SMA", 5), ("EMA", 21), ("SMA", 50), ("SMA", 200)]
BREADTH_LOOKBACKS = (1, 5)

# ---------------------------------------------------------------------------
# Supplemental tickers — always included regardless of CSV contents.
# Add any ticker missing from your nightly CSV feed here.
# Required fields: Ticker, Sector, Industry
# Optional: any CSV_PASSTHROUGH column (leave blank to use None)
# ---------------------------------------------------------------------------
_SUPPLEMENTAL_CSV = os.path.join(os.path.dirname(__file__), 'supplemental.csv')
SUPPLEMENTAL_TICKERS = (
    pd.read_csv(_SUPPLEMENTAL_CSV).to_dict('records')
    if os.path.exists(_SUPPLEMENTAL_CSV) else []
)

# ---------------------------------------------------------------------------
# Industry overrides — reclassify specific tickers into custom industries.
# Tickers must already exist in the CSV feed (or supplemental.csv).
# Required columns: Ticker, Industry, Sector
# ---------------------------------------------------------------------------
_INDUSTRY_OVERRIDES_CSV = os.path.join(os.path.dirname(__file__), 'industry_overrides.csv')
INDUSTRY_OVERRIDES: dict[str, dict] = {}
if os.path.exists(_INDUSTRY_OVERRIDES_CSV):
    _ov_df = pd.read_csv(_INDUSTRY_OVERRIDES_CSV)
    for _, _row in _ov_df.iterrows():
        ticker = str(_row["Ticker"]).strip()
        if ticker:
            INDUSTRY_OVERRIDES[ticker] = {
                "industry": str(_row["Industry"]).strip(),
                "sector":   str(_row["Sector"]).strip(),
            }
    print(f"Loaded {len(INDUSTRY_OVERRIDES)} industry overrides from industry_overrides.csv")

# ---------------------------------------------------------------------------
# Universe loading
# ---------------------------------------------------------------------------

COMPANY_NAME_COLUMNS = (
    "companyname", "company", "name", "securityname", "stockname", "tickername",
    "symbolname", "issuername", "instrumentname", "longname", "shortname",
    "securitydescription", "symboldescription", "tickerdescription", "description",
)
_COMPANY_NAMES_CSV = os.path.join(os.path.dirname(__file__), "Companynames.csv")


def normalized_column(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def company_name_from_fields(fields: dict) -> str | None:
    """Select a non-empty company name from common CSV or fundamentals fields."""
    normalized = {normalized_column(key): value for key, value in fields.items()}
    for key in COMPANY_NAME_COLUMNS:
        value = normalized.get(key)
        if isinstance(value, str):
            value = value.strip()
            if value and value.lower() not in {"nan", "none", "n/a", "null", "-"}:
                return value
    return None


def load_company_names(path: str = _COMPANY_NAMES_CSV) -> dict[str, str]:
    """Read the optional, locally maintained ticker-to-company-name directory."""
    if not os.path.isfile(path):
        print("Companynames.csv not found; using universe/fundamentals names only")
        return {}
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        columns = {normalized_column(col): col for col in df.columns}
        ticker_col = next((columns[key] for key in ("ticker", "symbol", "stocksymbol", "stockticker")
                           if key in columns), None)
        if ticker_col is None or not any(key in columns for key in COMPANY_NAME_COLUMNS):
            raise ValueError("expected a Ticker or Symbol column and a Company or Name column")
        names: dict[str, str] = {}
        conflicts = 0
        for row in df.to_dict("records"):
            ticker = row[ticker_col].strip().upper()
            name = company_name_from_fields(row)
            if not ticker or not name:
                continue
            if ticker in names and names[ticker] != name:
                conflicts += 1
            names.setdefault(ticker, name)
        print(f"Loaded {len(names)} company names from Companynames.csv")
        if conflicts:
            print(f"Warning: {conflicts} conflicting duplicate name rows; kept the first name for each ticker")
        return names
    except (OSError, ValueError, UnicodeError) as exc:
        print(f"Warning: could not read Companynames.csv: {exc}")
        return {}


def resolve_company_name(ticker: str, names: dict[str, str], universe_row: dict, fund: dict | None) -> str | None:
    return (names.get(ticker.strip().upper()) or company_name_from_fields(universe_row)
            or company_name_from_fields(fund or {}))


def load_universe(csv_url: str) -> pd.DataFrame:
    """Download and validate the stock universe CSV."""
    print("Fetching universe CSV...")
    df = pd.read_csv(csv_url)

    required = {"Ticker", "Sector", "Industry"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    total_before = len(df)

    if "AvgVol50" in df.columns:
        df["AvgVol50"] = pd.to_numeric(df["AvgVol50"], errors="coerce")
        df = df[df["AvgVol50"] >= MIN_AVG_VOLUME].copy()
        removed = total_before - len(df)
        print(f"Volume filter (AvgVol50 >= {MIN_AVG_VOLUME:,}): "
              f"{total_before} → {len(df)} stocks ({removed} removed)")
    else:
        print("Warning: AvgVol50 column not found, skipping volume filter")

    if "MarketCap" in df.columns:
        before = len(df)
        df["MarketCap"] = pd.to_numeric(df["MarketCap"], errors="coerce")
        df = df[df["MarketCap"] >= MIN_MARKET_CAP].copy()
        print(f"MarketCap filter (>= ${MIN_MARKET_CAP/1e6:.0f}M): "
              f"{before} → {len(df)} stocks ({before - len(df)} removed)")
    else:
        print("Warning: MarketCap column not found, skipping market cap filter")

    # Drop ETFs — identified by Exchange value or common ETF ticker patterns
    if "Exchange" in df.columns:
        before = len(df)
        etf_mask = df["Exchange"].astype(str).str.upper().isin(["ETF", "FUND"])
        df = df[~etf_mask].copy()
        removed = before - len(df)
        if removed:
            print(f"ETF filter: {before} → {len(df)} stocks ({removed} removed)")
    # Also drop tickers with common ETF suffixes just in case
    before = len(df)
    df = df[~df["Ticker"].apply(
        lambda t: any(t.endswith(s) for s in ['ETF', 'ETN', 'ETP'])
    )].copy()

    df["Ticker"] = df["Ticker"].astype(str).str.strip()
    df = df[df["Ticker"] != ""].reset_index(drop=True)
    # Keep a consistent text name field even when the feed has no names, so
    # supplemental rows with explicit names can be merged in the same column.
    df["name"] = [company_name_from_fields(row) for row in df.to_dict("records")]
    return df


def load_industry_rs(url: str) -> dict:
    """Fetch industry RS CSV, return {industry_name: percentile}."""
    if not url:
        print("Warning: INDUSTRIES_CSV_URL not set, rs_12m will be null for all industries")
        return {}
    try:
        df = pd.read_csv(url)
        df["Industry"]   = df["Industry"].astype(str).str.strip()
        df["Percentile"] = pd.to_numeric(df["Percentile"], errors="coerce")
        result = {row["Industry"]: row["Percentile"] for _, row in df.iterrows() if pd.notna(row["Percentile"])}
        print(f"Loaded industry RS for {len(result)} industries from external CSV")
        return result
    except Exception as e:
        print(f"Warning: failed to load industry RS CSV: {e}")
        return {}


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def calculate_dist_ma(close: pd.Series, ma_type: str, period: int) -> float | None:
    if len(close) < period:
        return None
    try:
        if ma_type == "EMA":
            ma = close.ewm(span=period, adjust=False).mean().iloc[-1]
        else:
            ma = close.rolling(window=period).mean().iloc[-1]
        current = close.iloc[-1]
        if ma == 0:
            return None
        return round(((current - ma) / ma) * 100, 2)
    except Exception:
        return None


def calculate_dist_ma_back(close: pd.Series, ma_type: str, period: int, back: int) -> float | None:
    """Same as calculate_dist_ma, but as of `back` trading bars ago (back=1 -> the prior bar)."""
    n = len(close) - back
    if back <= 0 or n < period:
        return None
    return calculate_dist_ma(close.iloc[:n], ma_type, period)


def calculate_ma_value(close: pd.Series, ma_type: str, period: int) -> float | None:
    if len(close) < period:
        return None
    try:
        if ma_type == "EMA":
            ma = close.ewm(span=period, adjust=False).mean().iloc[-1]
        else:
            ma = close.rolling(window=period).mean().iloc[-1]
        return round(float(ma), 4)
    except Exception:
        return None


SLOPE_LOOKBACK_RATIO = 0.15   # 15% of MA period
SLOPE_LOOKBACK_MIN   = 5      # floor: don't go below 5 bars
SLOPE_LOOKBACK_MAX   = 20     # ceiling: don't go above 20 bars

def calculate_slope_ma(close: pd.Series, ma_type: str, period: int) -> float | None:
    """% change of MA over a scaled lookback window (15% of period, clamped 5–20 bars)."""
    lookback = int(round(period * SLOPE_LOOKBACK_RATIO))
    lookback = max(SLOPE_LOOKBACK_MIN, min(SLOPE_LOOKBACK_MAX, lookback))
    if len(close) < period + lookback:
        return None
    try:
        if ma_type == "EMA":
            ma_series = close.ewm(span=period, adjust=False).mean()
        else:
            ma_series = close.rolling(window=period).mean()
        ma_today = ma_series.iloc[-1]
        ma_prev  = ma_series.iloc[-1 - lookback]
        if ma_prev == 0 or pd.isna(ma_prev) or pd.isna(ma_today):
            return None
        return round(((ma_today - ma_prev) / ma_prev) * 100, 2)
    except Exception:
        return None


def calculate_adr_pct(hist: pd.DataFrame, period: int = 20) -> float | None:
    try:
        capped = min(period, len(hist))
        adr = (hist["High"] - hist["Low"]).rolling(window=capped).mean().iloc[-1]
        current = hist["Close"].iloc[-1]
        if current and current > 0:
            return round((adr / current) * 100, 2)
    except Exception:
        pass
    return None


def calculate_rsi14(close: pd.Series, period: int = 14) -> tuple[float | None, dict | None]:
    """Return Wilder's RSI and the inputs needed to extend it by one session."""
    if len(close) < period + 1:
        return None, None
    try:
        delta  = close.diff().iloc[1:].values
        gains  = np.where(delta > 0,  delta, 0.0)
        losses = np.where(delta < 0, -delta, 0.0)

        avg_gain = gains[:period].mean()
        avg_loss = losses[:period].mean()

        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        rsi = 100.0 if avg_loss == 0 else round(100 - 100 / (1 + avg_gain / avg_loss), 2)
        return rsi, {
            "close": float(close.iloc[-1]),
            "avgGain": float(avg_gain),
            "avgLoss": float(avg_loss),
        }
    except Exception:
        return None, None


def calculate_spark_series(close: pd.Series, window: int = SPARK_WINDOW, points: int = SPARK_POINTS) -> list[float] | None:
    """Cumulative % return over the trailing `window` trading days, sampled at
    `points` evenly-spaced steps (~weekly). First point is always 0.0 (the
    rebase anchor); the last point lines up closely with the existing `3m`
    field for the same stock, since both use the same window."""
    if len(close) < window + 1:
        return None
    try:
        idxs = [int(round(x)) for x in np.linspace(-window, -1, points)]
        prices = [close.iloc[i] for i in idxs]
        if any(pd.isna(p) for p in prices):
            return None
        base = prices[0]
        if base == 0:
            return None
        return [round(((p / base) - 1) * 100, 2) for p in prices]
    except Exception:
        return None


def _naive_date_index(idx) -> pd.DatetimeIndex:
    """Tz-naive, midnight-normalised copy of a DatetimeIndex, so stock and ^GSPC bars match by calendar date
    (yf.Ticker().history() is tz-aware, yf.download() batch results are tz-naive)."""
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def calc_rs_high_age(close: pd.Series, spy_close: pd.Series) -> int | None:
    return calc_rs_high_stats(close, spy_close)[0]


def calc_rs_high_stats(close: pd.Series, spy_close: pd.Series) -> tuple[int | None, float | None]:
    """Sessions since the stock's RS line (stock close / ^GSPC close) last closed at a new 252-session high.
    0 = the stock's last bar, None = no RS-line high in the last RSNH_LOOKBACK_BARS bars.
    Also return the maximum of the latest 252 ratios for the next session's live scan.

    - Stock and ^GSPC are matched by DATE (reindex), never by position, and "today" is the stock's own last bar.
    - A bar is a new high if its RS >= the max of the prior RSNH_WINDOW bars (ties count, like new_52wk_high).
    - The full window is required (min_periods), so recent IPOs and gappy histories return None.
    - Up to RSNH_FFILL_LIMIT consecutive missing stock bars are forward-filled so one feed gap doesn't null the
      ticker; a filled bar only fills the lookback window and can never itself be the reported high.
    """
    stock = pd.Series(close.to_numpy(dtype=float), index=_naive_date_index(close.index))
    spx   = pd.Series(spy_close.to_numpy(dtype=float), index=_naive_date_index(spy_close.index))
    stock = stock[~stock.index.duplicated(keep="last")].dropna()
    spx   = spx[~spx.index.duplicated(keep="last")].dropna()
    if stock.empty or spx.empty:
        return None, None
    bench_day = spx.index[-1]
    spx     = spx[spx.index <= stock.index[-1]]
    aligned = stock.reindex(spx.index)
    real    = aligned.notna().to_numpy()
    rs      = aligned.ffill(limit=RSNH_FFILL_LIMIT) / spx
    window = rs.iloc[-RSNH_WINDOW:]
    next_high = None
    if stock.index[-1] == bench_day and len(window) == RSNH_WINDOW and np.isfinite(window).all() and (window > 0).all():
        next_high = float(window.max())
    prior_max = rs.shift(1).rolling(RSNH_WINDOW, min_periods=RSNH_WINDOW).max()
    is_high   = (rs >= prior_max).to_numpy() & real      # NaN comparisons evaluate to False
    for age in range(min(RSNH_LOOKBACK_BARS, len(is_high))):
        if is_high[-1 - age]:
            return age, next_high
    return None, next_high


def ants_ages(hist: pd.DataFrame) -> list[int]:
    """Daily PatternDetector.ants defaults. Age zero is the latest completed bar."""
    bars = hist.iloc[-49:]  # 30 bars for the oldest signal plus 19 more sessions
    prices = bars["Close"].tolist()
    volumes = bars["Volume"].tolist()
    ages = []
    for end in range(len(prices), 29, -1):
        base = prices[end-16]
        if not (base > 0 and (prices[end-1] - base) / base * 100 >= 20):
            continue
        if sum(prices[i] > prices[i-1] for i in range(end-15, end)) < 12:
            continue
        prior = sum(volumes[end-30:end-15]) / 15
        recent = sum(volumes[end-15:end]) / 15
        if not (prior > 0 and (recent - prior) / prior * 100 >= 20):
            continue
        # The chart compares two seven-session halves, skipping the oldest day.
        if sum(volumes[end-7:end]) > sum(volumes[end-14:end-7]):
            ages.append(len(prices) - end)
    return ages


def scan_reference(hist: pd.DataFrame) -> dict:
    """Inputs for the next session, using the same offsets as compute_metrics."""
    close, high, low = hist["Close"], hist["High"], hist["Low"]
    def value(series, n):
        return round(float(series.iloc[-n]), 6) if len(series) >= n else None
    return {
        "day": hist.index[-1].strftime("%Y-%m-%d"),
        "high": value(high, 1), "low": value(low, 1),
        "highs": {key: round(float(high.iloc[-n:].max()), 6)
                  for key, n in NEW_HIGH_WINDOWS.items() if len(high) >= n},
        # Adding the next session shifts each negative offset by one.
        "bases": {key: value(close, n) for key, n in
                  (("1w", 5), ("1m", 21), ("3m", 62), ("6m", 125), ("1y", 251))},
        "outgoing": {str(n): value(close, n) for kind, n in DIST_MA_COMBOS
                     if kind == "SMA" and n <= len(close)},
        "adrSum": round(float((high - low).iloc[-19:].sum()), 6),
        "adrCount": min(19, len(hist)),
        "avgRange10": float((high - low).iloc[-10:].mean()) if len(hist) >= 10 else None,
    }


class EquityHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def alert_calendar(as_of: pd.Timestamp) -> tuple[dict[str, pd.Timestamp], pd.Timestamp]:
    """Completed candle closes and the next session close, fixed before downloading bars."""
    today = as_of.tz_convert("America/New_York").tz_localize(None).normalize()
    start, end = today - pd.Timedelta(days=45), today + pd.Timedelta(days=8)
    days = pd.bdate_range(start, end).difference(EquityHolidays().holidays(start, end))
    short_fridays = USThanksgivingDay.dates(start, end) + pd.Timedelta(days=1)
    closes = {}
    for day, following in zip(days, days[1:]):
        early = day in short_fridays or (day.month, day.day) in {(7, 3), (12, 24)}
        close = day.tz_localize("America/New_York") + pd.Timedelta(hours=13 if early else 16)
        if close > as_of:
            return closes, close
        closes["d"] = close
        if day.to_period("W-FRI") != following.to_period("W-FRI"):
            closes["w"] = close
        if day.month != following.month:
            closes["m"] = close
    raise ValueError("No upcoming equity session in calendar window")


def compute_metrics(ticker: str, hist: pd.DataFrame, spy_hist: pd.DataFrame,
                    alert_closes: dict | None = None) -> dict | None:
    """Compute all price-derived metrics for a single ticker."""
    try:
        hist = hist.dropna(subset=["Close", "Open", "High", "Low"])
        if len(hist) < 2:
            return None

        close   = hist["Close"]
        current = close.iloc[-1]

        if current < MIN_PRICE:
            return None  # below minimum price threshold
        prev    = close.iloc[-2]

        daily       = (current / prev - 1) * 100
        one_week    = (current / close.iloc[-6]  - 1) * 100 if len(close) >= 6  else None
        one_month   = (current / close.iloc[-22] - 1) * 100 if len(close) >= 22 else None
        three_month = (current / close.iloc[-63] - 1) * 100 if len(close) >= 63 else None
        spark_3m    = calculate_spark_series(close)

        # YTD: vs the LAST close of the prior calendar year (standard definition). Using the first close of the
        # current year would drop that first session's move. Falls back to the first close of the current year
        # only when there are no prior-year bars (e.g. a stock that IPO'd this year).
        _cur_year  = hist.index[-1].year
        _prior_yr  = hist[hist.index.year < _cur_year]
        if len(_prior_yr) >= 1:
            ytd_base = _prior_yr["Close"].iloc[-1]
        else:
            _year_rows = hist[hist.index.year == _cur_year]
            ytd_base   = _year_rows["Close"].iloc[0] if len(_year_rows) >= 1 else None
        ytd = (current / ytd_base - 1) * 100 if ytd_base else None

        # vs SPY relative strength (1m, 3m, 6m, 12m)
        vs_spy_1m = vs_spy_3m = vs_spy_6m = vs_spy_12m = None
        six_month    = (current / close.iloc[-126] - 1) * 100 if len(close) >= 126 else None
        twelve_month = (current / close.iloc[-252] - 1) * 100 if len(close) >= 252 else None
        if spy_hist is not None:
            spy_close = spy_hist["Close"]
            if len(spy_close) >= 22 and len(close) >= 22:
                spy_1m    = (spy_close.iloc[-1] / spy_close.iloc[-22] - 1) * 100
                vs_spy_1m = round(one_month - spy_1m, 2) if one_month is not None else None
            if len(spy_close) >= 63 and len(close) >= 63:
                spy_3m    = (spy_close.iloc[-1] / spy_close.iloc[-63] - 1) * 100
                vs_spy_3m = round(three_month - spy_3m, 2) if three_month is not None else None
            if len(spy_close) >= 126 and len(close) >= 126:
                spy_6m    = (spy_close.iloc[-1] / spy_close.iloc[-126] - 1) * 100
                vs_spy_6m = round(six_month - spy_6m, 2) if six_month is not None else None
            if len(spy_close) >= 252 and len(close) >= 252:
                spy_12m    = (spy_close.iloc[-1] / spy_close.iloc[-252] - 1) * 100
                vs_spy_12m = round(twelve_month - spy_12m, 2) if twelve_month is not None else None

        # Weighted 3M RS (4×16-day periods, weights 40/20/20/20, vs SPX)
        # Replicates TradingView Pine Script formula
        weighted_rs_score = None
        weighted_rs_pct   = None
        WRS_THRESHOLDS = [
            (165.00, 99), (125.00, 95), (115.00, 90), (108.00, 80),
            (103.00, 70), (100.30, 60), (99.50,  50), (98.50,  40),
            (97.50,  30), (92.00,  20), (82.00,  10), (70.00,   1),
        ]
        try:
            if spy_hist is not None and len(close) >= 65 and len(spy_hist["Close"]) >= 65:
                sc = spy_hist["Close"]
                c, s = close.iloc[-1], sc.iloc[-1]
                stock_w = 0.40*(c/close.iloc[-17]) + 0.20*(c/close.iloc[-33]) + 0.20*(c/close.iloc[-49]) + 0.20*(c/close.iloc[-65])
                ref_w   = 0.40*(s/sc.iloc[-17])    + 0.20*(s/sc.iloc[-33])    + 0.20*(s/sc.iloc[-49])    + 0.20*(s/sc.iloc[-65])
                if abs(ref_w) >= 0.001:
                    raw = (stock_w / ref_w) * 100
                    weighted_rs_score = round(raw, 2)
                    # Map to percentile via thresholds
                    if raw >= WRS_THRESHOLDS[0][0]:
                        weighted_rs_pct = 99
                    elif raw <= WRS_THRESHOLDS[-1][0]:
                        weighted_rs_pct = 1
                    else:
                        for i in range(len(WRS_THRESHOLDS) - 1):
                            hi_v, hi_r = WRS_THRESHOLDS[i]
                            lo_v, lo_r = WRS_THRESHOLDS[i + 1]
                            if raw >= lo_v:
                                t = (raw - lo_v) / (hi_v - lo_v)
                                weighted_rs_pct = round(lo_r + t * (hi_r - lo_r))
                                break
        except Exception:
            pass


        today_high = hist["High"].iloc[-1]
        today_low  = hist["Low"].iloc[-1]
        cr = ((current - today_low) / (today_high - today_low) * 100) \
            if (today_high - today_low) > 0 else None

        # ADR%
        adr_pct = calculate_adr_pct(hist)

        # Relative volume: today's volume vs 50-day average volume
        rel_vol = None
        try:
            today_vol = hist["Volume"].iloc[-1]
            avg_vol   = hist["Volume"].iloc[-51:-1].mean()  # prior 50 days excluding today
            if avg_vol and avg_vol > 0 and not pd.isna(today_vol):
                rel_vol = round(float(today_vol) / float(avg_vol), 2)
        except Exception:
            pass

        # Multi-day relative volume: mean of the last N bars vs mean of the prior 50 bars
        vol_5d_vs_50d  = None
        vol_10d_vs_50d = None
        try:
            if len(hist) >= 55:
                recent_5 = hist["Volume"].iloc[-5:].mean()
                base_5   = hist["Volume"].iloc[-55:-5].mean()
                if base_5 and base_5 > 0 and not pd.isna(base_5) and not pd.isna(recent_5):
                    vol_5d_vs_50d = round(float(recent_5) / float(base_5), 2)
        except Exception:
            pass
        try:
            if len(hist) >= 60:
                recent_10 = hist["Volume"].iloc[-10:].mean()
                base_10   = hist["Volume"].iloc[-60:-10].mean()
                if base_10 and base_10 > 0 and not pd.isna(base_10) and not pd.isna(recent_10):
                    vol_10d_vs_50d = round(float(recent_10) / float(base_10), 2)
        except Exception:
            pass

        # Last bar volume + its % difference vs the 50-bar average volume (the 50 bars include the last bar,
        # same as the chart label): ((last volume / 50-bar average volume) - 1) * 100
        vol_last    = None
        vol_pct_chg = None
        try:
            _lv = hist["Volume"].iloc[-1]
            if not pd.isna(_lv):
                vol_last = int(_lv)
                if len(hist) >= 50:
                    _avg50 = hist["Volume"].iloc[-50:].mean()
                    if _avg50 and _avg50 > 0 and not pd.isna(_avg50):
                        vol_pct_chg = round((float(_lv) / float(_avg50) - 1) * 100, 2)
        except Exception:
            pass

        # U/D Volume Ratio: sum of up-day volume / sum of down-day volume over 20 and 50 days
        ud_vol_ratio_20 = None
        ud_vol_ratio_50 = None
        try:
            if len(hist) >= 21:
                h20 = hist.iloc[-21:]
                up_vol_20 = h20["Volume"].where(h20["Close"] > h20["Close"].shift(1), 0).iloc[1:].sum()
                dn_vol_20 = h20["Volume"].where(h20["Close"] < h20["Close"].shift(1), 0).iloc[1:].sum()
                if dn_vol_20 and dn_vol_20 > 0:
                    ud_vol_ratio_20 = round(float(up_vol_20) / float(dn_vol_20), 1)
            if len(hist) >= 51:
                h50 = hist.iloc[-51:]
                up_vol_50 = h50["Volume"].where(h50["Close"] > h50["Close"].shift(1), 0).iloc[1:].sum()
                dn_vol_50 = h50["Volume"].where(h50["Close"] < h50["Close"].shift(1), 0).iloc[1:].sum()
                if dn_vol_50 and dn_vol_50 > 0:
                    ud_vol_ratio_50 = round(float(up_vol_50) / float(dn_vol_50), 1)
        except Exception:
            pass

        # Dist/MA for all combos
        dist_ma = {
            ma_type + str(period): calculate_dist_ma(close, ma_type, period)
            for ma_type, period in DIST_MA_COMBOS
        }

        # Breadth history for the market-page MA cards: dist_ma of the 4 card MAs as of 1 and 5 bars ago.
        # Internal only - main() aggregates it into snapshot["ma_breadth_prev"] and strips "_brd" from the row.
        brd = {
            "n": len(close),
            "d": {
                back: {
                    ma_type + str(period): calculate_dist_ma_back(close, ma_type, period, back)
                    for ma_type, period in BREADTH_MAS
                }
                for back in BREADTH_LOOKBACKS
            },
        }

        # Slope/MA for all combos: % change of the MA over a scaled lookback
        # (15% of period, clamped to 5-20 bars -> 5/5/5/5/8/10/20/20 for periods 5/8/10/21/50/65/150/200).
        # scans.js slope tooltips quote these lookbacks - update them if the SLOPE_LOOKBACK_* constants change.
        slope_ma = {
            ma_type + str(period): calculate_slope_ma(close, ma_type, period)
            for ma_type, period in DIST_MA_COMBOS
        }

        # Raw MA values (for MA vs MA cross comparisons)
        ma_val = {
            ma_type + str(period): calculate_ma_value(close, ma_type, period)
            for ma_type, period in DIST_MA_COMBOS
        }

        # Yesterday's MA values (for crossover detection)
        close_prev = close.iloc[:-1]
        ma_val_prev = {
            ma_type + str(period): calculate_ma_value(close_prev, ma_type, period)
            for ma_type, period in DIST_MA_COMBOS
        }

        # MA crossovers today: store set of "fast|slow|direction" strings
        # e.g. "SMA5|SMA50|above" means SMA5 crossed above SMA50 today
        ma_crossovers: set[str] = set()
        for ma1, p1 in DIST_MA_COMBOS:
            for ma2, p2 in DIST_MA_COMBOS:
                if ma1 == ma2 and p1 == p2:
                    continue
                k1, k2 = ma1 + str(p1), ma2 + str(p2)
                today1, today2   = ma_val.get(k1),      ma_val.get(k2)
                prev1,  prev2    = ma_val_prev.get(k1), ma_val_prev.get(k2)
                if None in (today1, today2, prev1, prev2):
                    continue
                # Crossed above: was below/equal yesterday, above today
                if prev1 <= prev2 and today1 > today2:
                    ma_crossovers.add(f"{k1}|{k2}|above")
                # Crossed below: was above/equal yesterday, below today
                elif prev1 >= prev2 and today1 < today2:
                    ma_crossovers.add(f"{k1}|{k2}|below")

        # Price MA crossovers today: store set of "MAkey|direction" strings
        # e.g. "SMA50|above" means price crossed above SMA50 today
        price_ma_crossovers: set[str] = set()
        for ma_type, period in DIST_MA_COMBOS:
            key = ma_type + str(period)
            dist_today = dist_ma.get(key)          # today: (price - MA) / MA * 100
            ma_prev    = ma_val_prev.get(key)       # yesterday's MA value
            if dist_today is None or ma_prev is None or ma_prev == 0:
                continue
            dist_prev = (close_prev.iloc[-1] - ma_prev) / ma_prev * 100
            # Crossed above: was at or below MA yesterday, above today
            if dist_prev <= 0 and dist_today > 0:
                price_ma_crossovers.add(f"{key}|above")
            # Crossed below: was at or above MA yesterday, below today
            elif dist_prev >= 0 and dist_today < 0:
                price_ma_crossovers.add(f"{key}|below")

        # Today's OHLC — needed for range metrics and candle patterns below
        _o, _c = hist["Open"].iloc[-1], hist["Close"].iloc[-1]
        _h, _l = hist["High"].iloc[-1], hist["Low"].iloc[-1]

        # Narrow range metrics
        # range_vs_adr: today's H-L range as % of price, divided by ADR% — ratio of today vs average
        # range_rank: number of consecutive prior bars with a strictly wider range (up to 19).
        # The current bar counts toward NR(N), so the scanner tests rank >= N - 1.
        range_vs_adr = None
        range_rank   = None
        try:
            today_range_pct = (_h - _l) / current * 100 if current > 0 else None
            if today_range_pct is not None and adr_pct and adr_pct > 0:
                range_vs_adr = round(today_range_pct / adr_pct * 100, 1)  # e.g. 45 means 45% of ADR
            if len(hist) >= 2:
                today_hl = _h - _l
                # Calculate the existing high-low ranges in one vectorized operation.
                prior_ranges = hist["High"].to_numpy()[-20:-1] - hist["Low"].to_numpy()[-20:-1]
                rank = 0
                for prev_hl in reversed(prior_ranges):
                    if today_hl < prev_hl:
                        rank += 1
                    else:
                        break
                range_rank = rank  # e.g. 6 means today is the strict NR7 (or longer).
        except Exception:
            pass

        # Gap %: today's open vs prior day's high/low (true gap — no range overlap)
        # Gap up:   today_open > prev_high  → gap_pct = (today_open - prev_high) / prev_high * 100  (positive)
        # Gap down: today_open < prev_low   → gap_pct = (today_open - prev_low)  / prev_low  * 100  (negative)
        # No gap: today_open within prev range → gap_pct = 0
        gap_pct = None
        try:
            today_open = hist["Open"].iloc[-1]
            prev_high  = hist["High"].iloc[-2]
            prev_low   = hist["Low"].iloc[-2]
            if prev_high > 0 and prev_low > 0:
                if today_open > prev_high:
                    gap_pct = round((today_open - prev_high) / prev_high * 100, 2)
                elif today_open < prev_low:
                    gap_pct = round((today_open - prev_low) / prev_low * 100, 2)
                else:
                    gap_pct = 0.0
        except Exception:
            pass

        # Gap history: the same true-gap % as gap_pct, for each of the last GAP_LOOKBACK_BARS bars.
        # gap_hist[0] = today (identical to gap_pct), [1] = yesterday, ... Powers the scan's "gapped within N days" filter.
        # An entry is null when that bar has no prior bar to compare against. Same rule as gap_pct above:
        # gap up = open above prior high (+%), gap down = open below prior low (-%), otherwise 0.
        gap_hist = []
        try:
            _gh_open = hist["Open"].to_numpy()
            _gh_high = hist["High"].to_numpy()
            _gh_low  = hist["Low"].to_numpy()
            for _gh_age in range(GAP_LOOKBACK_BARS):
                _gh_i = len(hist) - 1 - _gh_age
                if _gh_i < 1:
                    gap_hist.append(None)
                    continue
                _gh_o, _gh_ph, _gh_pl = _gh_open[_gh_i], _gh_high[_gh_i - 1], _gh_low[_gh_i - 1]
                if _gh_ph > 0 and _gh_pl > 0:
                    if _gh_o > _gh_ph:
                        gap_hist.append(round(float((_gh_o - _gh_ph) / _gh_ph * 100), 2))
                    elif _gh_o < _gh_pl:
                        gap_hist.append(round(float((_gh_o - _gh_pl) / _gh_pl * 100), 2))
                    else:
                        gap_hist.append(0.0)
                else:
                    gap_hist.append(None)
        except Exception:
            gap_hist = []

        # Inside day: today's high < prev high AND today's low > prev low
        inside_day = bool(
            hist["High"].iloc[-1] < hist["High"].iloc[-2] and
            hist["Low"].iloc[-1]  > hist["Low"].iloc[-2]
        ) if len(hist) >= 2 else False

        # Double inside day: bar[-1] inside bar[-2], AND bar[-2] inside bar[-3]
        double_inside_day = bool(
            hist["High"].iloc[-1] < hist["High"].iloc[-2] and
            hist["Low"].iloc[-1]  > hist["Low"].iloc[-2] and
            hist["High"].iloc[-2] < hist["High"].iloc[-3] and
            hist["Low"].iloc[-2]  > hist["Low"].iloc[-3]
        ) if len(hist) >= 3 else False

        # Outside day: today's high > prev high AND today's low < prev low (engulfs prior range)
        outside_day = bool(
            hist["High"].iloc[-1] > hist["High"].iloc[-2] and
            hist["Low"].iloc[-1]  < hist["Low"].iloc[-2]
        ) if len(hist) >= 2 else False

        # Hammer / Bullish Hammer
        _body        = abs(_c - _o)
        _candle_range = _h - _l
        _lower_shadow = min(_o, _c) - _l
        _upper_shadow = _h - max(_o, _c)
        hammer = bool(
            _candle_range > 0 and
            _body <= 0.3 * _candle_range and
            _lower_shadow >= 2 * _body and
            _upper_shadow <= 0.1 * _candle_range
        )

        # Doji (long-legged cross): small body, centered, balanced wicks, on a normal-sized bar. All must hold:
        #   1. body <= 5% of the bar's range
        #   2. both wicks > 0 AND shorter wick >= 0.60 x longer wick (centered; rejects gravestone / dragonfly)
        #   3. range between 0.5x and 2x the average high-low range of the prior 10 bars
        #      (rejects flat bars below the band and blowout bars above it)
        # Needs 10 prior bars; with less history it returns False.
        # NOTE: weekly/monthly version lives in detect_patterns() below -- keep both in sync.
        _avg_prior_range = (
            (hist["High"] - hist["Low"]).iloc[-11:-1].mean() if len(hist) >= 11 else None
        )
        doji = bool(
            _avg_prior_range is not None and
            _candle_range > 0 and
            _body <= 0.05 * _candle_range and
            _upper_shadow > 0 and
            _lower_shadow > 0 and
            min(_upper_shadow, _lower_shadow) >= 0.60 * max(_upper_shadow, _lower_shadow) and
            0.5 * _avg_prior_range <= _candle_range <= 2.0 * _avg_prior_range
        )

        _prev_low   = hist["Low"].iloc[-2]
        _prev_close = hist["Close"].iloc[-2]

        # Pocket Pivot: today closes up AND today's volume > max down-volume of prior 10 days
        pocket_pivot = False
        try:
            if len(hist) >= 12:   # 11 prior bars needed so the oldest of the 10 days has a bar before it
                today_vol  = hist["Volume"].iloc[-1]
                # Flag down days on the FULL history, then take the last 10. Shifting inside the
                # 10-row slice left its oldest day with no prior close, so it could never count as down.
                is_down    = (hist["Close"] < hist["Close"].shift(1)).values
                prior_10   = hist.iloc[-11:-1]
                down_days  = prior_10[is_down[-11:-1]]
                max_down_vol = down_days["Volume"].max() if len(down_days) > 0 else 0
                pocket_pivot = bool(
                    _c > _prev_close and
                    today_vol > max_down_vol
                )
        except Exception:
            pass

        # Bullish Reversal Bar: undercuts prev low, closes above prev close
        bullish_reversal_bar = bool(
            _l < _prev_low and
            _c > _prev_close
        ) if len(hist) >= 2 else False

        # Upside Reversal: opens inside prev range (no gap below prev low), undercuts prev low
        # intraday, then closes back above prev low AND above its own open, in the top third of
        # today's range. Mutually exclusive with Oops (which needs an open BELOW prev low).
        upside_reversal = bool(
            _candle_range > 0 and
            _o >= _prev_low and
            _l < _prev_low and
            _c > _prev_low and
            _c > _o and
            _c >= (_l + _candle_range * (2 / 3))
        ) if len(hist) >= 2 else False

        # Oops Reversal: opens below prev low, closes above prev low
        _prev_low2 = hist["Low"].iloc[-2]
        oops_reversal = bool(
            hist["Open"].iloc[-1] < _prev_low2 and
            _c > _prev_low2
        ) if len(hist) >= 2 else False

        # ── Weekly & Monthly pattern detection ────────────────────────────
        def detect_patterns(h: pd.DataFrame) -> dict:
            """Run all pattern checks on the last 2 bars of a resampled DataFrame."""
            out = {k: False for k in [
                "inside_day", "double_inside_day", "outside_day", "hammer", "doji",
                "bullish_reversal_bar", "upside_reversal",
                "oops_reversal", "pocket_pivot",
            ]}
            if len(h) < 2:
                return out
            h = h.dropna(subset=["Open", "High", "Low", "Close"])
            if len(h) < 2:
                return out
            try:
                o, c = h["Open"].iloc[-1], h["Close"].iloc[-1]
                hi, lo = h["High"].iloc[-1], h["Low"].iloc[-1]
                p_hi, p_lo = h["High"].iloc[-2], h["Low"].iloc[-2]
                p_close = h["Close"].iloc[-2]
                body         = abs(c - o)
                candle_range = hi - lo
                lower_shadow = min(o, c) - lo
                upper_shadow = hi - max(o, c)
                out["inside_day"]     = bool(hi < p_hi and lo > p_lo)
                out["double_inside_day"] = bool(
                    len(h) >= 3 and
                    hi < p_hi and lo > p_lo and
                    p_hi < h["High"].iloc[-3] and p_lo > h["Low"].iloc[-3]
                )
                out["outside_day"]    = bool(hi > p_hi and lo < p_lo)
                out["hammer"]         = bool(
                    candle_range > 0 and body <= 0.3 * candle_range and
                    lower_shadow >= 2 * body and upper_shadow <= 0.1 * candle_range
                )
                # Long-legged cross doji -- same rule as the daily one above (keep in sync).
                prior_rng = (h["High"] - h["Low"]).iloc[-11:-1].mean() if len(h) >= 11 else None
                out["doji"]           = bool(
                    prior_rng is not None and
                    candle_range > 0 and
                    body <= 0.05 * candle_range and
                    upper_shadow > 0 and
                    lower_shadow > 0 and
                    min(upper_shadow, lower_shadow) >= 0.60 * max(upper_shadow, lower_shadow) and
                    0.5 * prior_rng <= candle_range <= 2.0 * prior_rng
                )
                out["bullish_reversal_bar"] = bool(lo < p_lo and c > p_close)
                out["upside_reversal"]      = bool(
                    candle_range > 0 and
                    o >= p_lo and lo < p_lo and
                    c > p_lo and c > o and
                    c >= (lo + candle_range * (2 / 3))
                )
                out["oops_reversal"]  = bool(o < p_lo and c > p_lo)
                # Pocket pivot on weekly/monthly: close up AND volume > max down-bar vol of prior 10 bars
                if len(h) >= 12:   # 11 prior bars needed (see daily pocket pivot note)
                    today_vol2  = h["Volume"].iloc[-1]
                    is_down_bar = (h["Close"] < h["Close"].shift(1)).values
                    prior_10_2  = h.iloc[-11:-1]
                    down_bars   = prior_10_2[is_down_bar[-11:-1]]
                    max_dv      = down_bars["Volume"].max() if len(down_bars) > 0 else 0
                    out["pocket_pivot"] = bool(c > p_close and today_vol2 > max_dv)
            except Exception:
                pass
            return out

        # Resample to weekly (week ending Friday) and monthly
        weekly_hist  = hist.resample("W-FRI").agg({
            "Open": "first", "High": "max", "Low": "min",
            "Close": "last", "Volume": "sum",
        }).dropna(subset=["Close"])
        monthly_hist = hist.resample("ME").agg({
            "Open": "first", "High": "max", "Low": "min",
            "Close": "last", "Volume": "sum",
        }).dropna(subset=["Close"])

        weekly_patterns  = detect_patterns(weekly_hist)
        monthly_patterns = detect_patterns(monthly_hist)

        # Scans keep their developing candles. Alerts need the last completed
        # period, even when the next week or month has already started.
        closed_patterns = {}
        for tf, stamp in (alert_closes or {}).items():
            day = stamp.tz_localize(None).normalize()
            if hist.index.tz is not None:
                day = day.tz_localize(hist.index.tz)
            if day not in hist.index:
                continue
            if tf == "d":
                flags = detect_patterns(hist.loc[:day].tail(12))
            else:
                series, current_flags = ((weekly_hist, weekly_patterns) if tf == "w"
                                         else (monthly_hist, monthly_patterns))
                offset = pd.offsets.Week(weekday=4) if tf == "w" else pd.offsets.MonthEnd()
                label = offset.rollforward(day)
                flags = current_flags if label == series.index[-1] else detect_patterns(series.loc[:label])
            closed_patterns[tf] = {
                "keys": [key for key, matched in flags.items() if matched],
                "price": round(float(close.loc[day]), 2),
            }

        # Weekly and monthly closing range
        def calc_cr(h: pd.DataFrame):
            if len(h) < 1:
                return None
            h = h.dropna(subset=["High", "Low", "Close"])
            if len(h) < 1:
                return None
            try:
                hi = h["High"].iloc[-1]
                lo = h["Low"].iloc[-1]
                cl = h["Close"].iloc[-1]
                return round((cl - lo) / (hi - lo) * 100, 1) if (hi - lo) > 0 else None
            except Exception:
                return None

        cr_w = calc_cr(weekly_hist)
        cr_m = calc_cr(monthly_hist)

        # 52-week high/low — compare today's bar against the prior 252 sessions (excluding today)
        new_52wk_high = False
        new_52wk_low  = False
        pct_from_52wk_low = None
        pct_from_52wk_high = None
        high_52wk_level = None
        low_52wk_level  = None
        try:
            prior = hist.iloc[-253:-1]  # prior 252 sessions, excluding today
            if len(prior) >= 20:    # need enough history to be meaningful
                high_52w = prior["High"].max()
                low_52w  = prior["Low"].min()
                today_high = hist["High"].iloc[-1]
                today_low  = hist["Low"].iloc[-1]
                new_52wk_high = bool(today_high >= high_52w)
                new_52wk_low  = bool(today_low  <= low_52w)
                # Full 52-week levels INCLUDING today's bar — tomorrow's reference for the
                # browser's live new-high / new-low check (market.js, Top Movers)
                high_52wk_level = round(float(max(high_52w, today_high)), 4)
                low_52wk_level  = round(float(min(low_52w,  today_low)),  4)
                if low_52w and low_52w > 0:
                    pct_from_52wk_low = round((current / low_52w - 1) * 100, 2)
                # % from 52-week high, from our own history (same high as new_52wk_high, includes today's bar).
                # Overrides the CSV feed's value, which can lag / use a different basis. Always <= 0.
                if high_52wk_level and high_52wk_level > 0:
                    pct_from_52wk_high = round((current / high_52wk_level - 1) * 100, 2)
        except Exception:
            pass

        # New 1M / 3M / 6M highs - today's High vs the max High of the prior N sessions (excluding today).
        # count() == N requires a full, gap-free window; short or gappy history leaves the flag False.
        # Windows are nested (a new 6M high is always also a new 3M and 1M high).
        new_nm_high = {k: False for k in NEW_HIGH_WINDOWS}
        try:
            today_high_nm = hist["High"].iloc[-1]
            for _k, _n in NEW_HIGH_WINDOWS.items():
                prior_nm = hist["High"].iloc[-(_n + 1):-1]
                if prior_nm.count() == _n:
                    new_nm_high[_k] = bool(today_high_nm >= prior_nm.max())
        except Exception:
            pass

        # HV1 recency: sessions since the most recent bar whose volume was strictly greater than
        # every one of its prior 252 bars (highest volume in 1 year). 0 = today, null = no HV1
        # print in the last HV1_LOOKBACK_BARS bars. min_periods=252 means a bar with a short or
        # gappy (NaN) lookback can never qualify, so recent IPOs don't light up.
        hv1_age = None
        try:
            vol       = hist["Volume"]
            prior_max = vol.shift(1).rolling(HV1_WINDOW, min_periods=HV1_WINDOW).max()
            is_hv1    = (vol > prior_max).to_numpy()      # NaN comparisons evaluate to False
            for age in range(min(HV1_LOOKBACK_BARS, len(is_hv1))):
                if is_hv1[-1 - age]:
                    hv1_age = age
                    break
        except Exception:
            pass

        # RS line new-high recency (stock close / ^GSPC close at a new 252-session high) - see calc_rs_high_age.
        # Null when ^GSPC is unavailable, history is short/gappy, or there is no RS high in the last 10 bars.
        rs_high_age = rs_high_252 = None
        try:
            if spy_hist is not None:
                rs_high_age, rs_high_252 = calc_rs_high_stats(hist["Close"], spy_hist["Close"])
        except Exception:
            pass

        rsi14, rsi_state = calculate_rsi14(close)
        scan_ref = scan_reference(hist)
        scan_ref["rsHigh252"] = rs_high_252
        if rsi_state is not None:
            scan_ref["rsi14"] = rsi_state

        return {
            "price":      round(float(current), 2),
            "from_open_pct": round(float((_c / _o - 1) * 100), 2) if _o > 0 and _c > 0 else None,
            "scan_ref":   scan_ref,
            "closed_patterns": closed_patterns,
            "inside_day": inside_day,
            "double_inside_day": double_inside_day,
            "outside_day": outside_day,
            "hammer":              hammer,
            "doji":                doji,
            "bullish_reversal_bar": bullish_reversal_bar,
            "upside_reversal":      upside_reversal,
            "oops_reversal":        oops_reversal,
            "pocket_pivot":         pocket_pivot,
            # Weekly patterns
            "inside_day_w":          weekly_patterns["inside_day"],
            "double_inside_day_w":   weekly_patterns["double_inside_day"],
            "outside_day_w":         weekly_patterns["outside_day"],
            "hammer_w":              weekly_patterns["hammer"],
            "doji_w":                weekly_patterns["doji"],
            "bullish_reversal_bar_w":weekly_patterns["bullish_reversal_bar"],
            "upside_reversal_w":     weekly_patterns["upside_reversal"],
            "oops_reversal_w":       weekly_patterns["oops_reversal"],
            "pocket_pivot_w":        weekly_patterns["pocket_pivot"],
            # Monthly patterns
            "inside_day_m":          monthly_patterns["inside_day"],
            "double_inside_day_m":   monthly_patterns["double_inside_day"],
            "outside_day_m":         monthly_patterns["outside_day"],
            "hammer_m":              monthly_patterns["hammer"],
            "doji_m":                monthly_patterns["doji"],
            "bullish_reversal_bar_m":monthly_patterns["bullish_reversal_bar"],
            "upside_reversal_m":     monthly_patterns["upside_reversal"],
            "oops_reversal_m":       monthly_patterns["oops_reversal"],
            "pocket_pivot_m":        monthly_patterns["pocket_pivot"],
            "new_52wk_high":        new_52wk_high,
            "new_52wk_low":         new_52wk_low,
            "new_1m_high":          new_nm_high["1m"],
            "new_3m_high":          new_nm_high["3m"],
            "new_6m_high":          new_nm_high["6m"],
            "high_52wk":            high_52wk_level,
            "low_52wk":             low_52wk_level,
            "PctFrom52WkLow":       pct_from_52wk_low,
            "PctFrom52WkHigh":      pct_from_52wk_high,
            "daily":      round(daily, 2),
            "1w":         round(one_week, 2)    if one_week    is not None else None,
            "1m":         round(one_month, 2)   if one_month   is not None else None,
            "3m":        round(three_month, 2) if three_month is not None else None,
            "spark_3m":  spark_3m,
            "6m":        round(six_month, 2)   if six_month   is not None else None,
            "1y":         round(twelve_month, 2) if twelve_month is not None else None,
            "ytd":       round(ytd, 2)         if ytd         is not None else None,
            "vs_spy":     vs_spy_1m,
            "vs_spy_3m":  vs_spy_3m,
            "vs_spy_6m":  vs_spy_6m,
            "vs_spy_12m": vs_spy_12m,
            "weighted_rs_score": weighted_rs_score,
            "weighted_rs_pct":   weighted_rs_pct,
            "cr":        round(cr, 1)          if cr          is not None else None,
            "cr_w":      cr_w,
            "cr_m":      cr_m,
            "adr_pct":   adr_pct,
            "rel_vol":        rel_vol,
            "vol_5d_vs_50d":  vol_5d_vs_50d,
            "vol_10d_vs_50d": vol_10d_vs_50d,
            "vol_last":       vol_last,
            "vol_pct_chg":    vol_pct_chg,
            "hv1_age":        hv1_age,
            "ants_ages":      ants_ages(hist),
            "rs_high_age":    rs_high_age,
            "ud_vol_ratio_20": ud_vol_ratio_20,
            "ud_vol_ratio_50": ud_vol_ratio_50,
            "dist_ma":   dist_ma,
            "_brd":      brd,
            "slope_ma":  slope_ma,
            "ma_val":    ma_val,
            "ma_crossovers":       list(ma_crossovers),
            "price_ma_crossovers": list(price_ma_crossovers),
            "gap_pct":             gap_pct,
            "gap_hist":            gap_hist,
            "range_vs_adr":        range_vs_adr,
            "range_rank":          range_rank,
            "rsi14":               rsi14,
        }
    except Exception as e:
        print(f"  Metric error [{ticker}]: {e}")
        return None


# ---------------------------------------------------------------------------
# Parallel history fetching
# ---------------------------------------------------------------------------

def fetch_history_batch(tickers: list[str], max_workers: int = 10) -> dict[str, pd.DataFrame]:
    """
    Fetch 14mo daily history for all tickers using yf.download() in 100-ticker chunks.
    Falls back to per-ticker ThreadPoolExecutor for any chunk that fails.
    Returns dict of ticker -> DataFrame.
    """
    results: dict[str, pd.DataFrame] = {}
    CHUNK = 100

    chunks = [tickers[i:i+CHUNK] for i in range(0, len(tickers), CHUNK)]
    print(f"Downloading history for {len(tickers)} tickers "
          f"in {len(chunks)} chunks of {CHUNK}...")

    for idx, chunk in enumerate(chunks):
        print(f"  Chunk {idx+1}/{len(chunks)} ({len(chunk)} tickers)...", end=" ", flush=True)
        try:
            raw = yf.download(
                chunk,
                period="14mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
            if len(chunk) == 1:
                df = raw.dropna(how="all")
                if len(df) >= 2:
                    results[chunk[0]] = df
                ok = 1 if len(df) >= 2 else 0
            else:
                ok = 0
                for ticker in chunk:
                    try:
                        df = raw[ticker].dropna(how="all")
                        if len(df) >= 2:
                            results[ticker] = df
                            ok += 1
                    except Exception:
                        pass
            print(f"ok={ok}/{len(chunk)}")
        except Exception as e:
            print(f"batch failed ({e}), falling back to per-ticker...")
            def _fetch_one(t: str):
                try:
                    df = yf.Ticker(t).history(period="14mo", auto_adjust=False)
                    return t, df if len(df) >= 2 else None
                except Exception:
                    return t, None

            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(_fetch_one, t): t for t in chunk}
                ok = 0
                for fut in as_completed(futs):
                    t, df = fut.result()
                    if df is not None:
                        results[t] = df
                        ok += 1
            print(f"fallback ok={ok}/{len(chunk)}")

        time.sleep(0.5)  # polite pause between chunks

    print(f"History ready for {len(results)}/{len(tickers)} tickers\n")
    return results


# ---------------------------------------------------------------------------
# JSON sanitize
# ---------------------------------------------------------------------------

def build_ma_breadth_prev(all_rows: list[dict], spy_hist: pd.DataFrame | None) -> dict:
    """Aggregate per-stock `_brd` history into market-wide above/total counts per card per lookback.
    Pops `_brd` from every row so it never reaches snapshot.json."""
    out: dict = {"dates": {}, "counts": {}}
    brds = [r.pop("_brd", None) for r in all_rows]
    brds = [b for b in brds if b]

    for back in BREADTH_LOOKBACKS:
        counts = {"SMA5": [0, 0], "EMA21": [0, 0], "SMA50": [0, 0], "SMA200": [0, 0]}  # [above, total]
        for b in brds:
            if b["n"] <= back:
                continue  # stock had no bar that far back
            d = b["d"][back]
            d50 = d.get("SMA50")
            above50 = d50 is not None and d50 > 0
            for key in ("SMA5", "EMA21"):
                counts[key][1] += 1
                v = d.get(key)
                if v is not None and v > 0 and above50:
                    counts[key][0] += 1
            for key in ("SMA50", "SMA200"):
                v = d.get(key)
                if v is None:
                    continue
                counts[key][1] += 1
                if v > 0:
                    counts[key][0] += 1
        out["counts"][str(back)] = {k: {"above": v[0], "total": v[1]} for k, v in counts.items()}
        if spy_hist is not None and len(spy_hist) > back:
            out["dates"][str(back)] = spy_hist.index[-1 - back].strftime("%Y-%m-%d")
    if spy_hist is not None and len(spy_hist):
        out["dates"]["0"] = spy_hist.index[-1].strftime("%Y-%m-%d")
    return out


def sanitize(obj):
    """Recursively strip NaN/Inf and convert numpy scalars for JSON serialization."""
    if hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float):
        return None if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def assign_industry_rs_percentiles(summaries):
    """Rank clipped excess returns across all eligible industries for each horizon."""
    for period in ("3m", "6m"):
        field = f"avg_vs_spy_{period}_clip"
        values = pd.Series({name: row.get(field) for name, row in summaries.items()}, dtype=float)
        ranks = values.where(np.isfinite(values)).rank(method="average")
        count = ranks.count()
        for name, rank in ranks.items():
            score = None
            if pd.notna(rank):
                # Match Math.round in the legacy snapshot reader, including half points.
                score = 50 if count == 1 else 1 + int(98 * (rank - 1) / (count - 1) + 0.5)
            summaries[name][f"rs_{period}"] = score


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(*, benchmark_history=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir",           default="data",                      help="Output directory")
    parser.add_argument("--csv-url",           default=DEFAULT_CSV_URL,             help="URL of RS stock universe CSV")

    parser.add_argument("--workers",           type=int, default=10,                help="Threads for fallback fetches")
    args = parser.parse_args()

    if not args.csv_url:
        raise SystemExit("Error: --csv-url is required (or set CSV_URL env var)")

    os.makedirs(args.out_dir, exist_ok=True)

    # Load fundamentals cache (written weekly by build_fundamentals.yml)
    fundamentals_path = os.path.join(args.out_dir, "fundamentals.json")
    fundamentals_cache: dict = {}
    if os.path.exists(fundamentals_path):
        try:
            with open(fundamentals_path, "r", encoding="utf-8") as f:
                fundamentals_cache = json.load(f).get("fundamentals", {})
            print(f"Loaded fundamentals for {len(fundamentals_cache)} tickers")
        except Exception as e:
            print(f"Warning: could not load fundamentals.json: {e}")
    else:
        print("Warning: fundamentals.json not found, skipping fundamental fields")

    # 1. Load & filter universe
    universe = load_universe(args.csv_url)
    company_names = load_company_names()
    industry_rs_map = load_industry_rs(INDUSTRIES_CSV_URL)

    # Inject supplemental tickers (bypass all filters — manually curated)
    if SUPPLEMENTAL_TICKERS:
        existing = set(universe["Ticker"].tolist())
        new_rows = [t for t in SUPPLEMENTAL_TICKERS if t["Ticker"] not in existing]
        if new_rows:
            supplement_df = pd.DataFrame(new_rows)
            supplement_df["name"] = [company_name_from_fields(row) for row in new_rows]
            # Ensure all expected columns exist (fill missing with NaN)
            for col in universe.columns:
                if col not in supplement_df.columns:
                    supplement_df[col] = None
            supplement_df = supplement_df[universe.columns]  # align column order
            universe = pd.concat([universe, supplement_df], ignore_index=True)
            print(f"Supplemental tickers added: {[r['Ticker'] for r in new_rows]}")
        else:
            print("Supplemental tickers: all already present in CSV")

    # Drop excluded industries entirely (uses the override industry when a ticker has one). Runs after the
    # supplemental injection so supplemental tickers are covered, and before price histories are fetched.
    if EXCLUDED_INDUSTRIES and len(universe):
        def _final_industry(row):
            ov = INDUSTRY_OVERRIDES.get(str(row["Ticker"]).strip())
            return str(ov["industry"] if ov else row["Industry"]).strip().lower()
        excl_mask = universe.apply(_final_industry, axis=1).isin(EXCLUDED_INDUSTRIES)
        if excl_mask.any():
            print(f"Excluded industries {sorted(EXCLUDED_INDUSTRIES)}: removed {int(excl_mask.sum())} tickers")
            universe = universe[~excl_mask].reset_index(drop=True)

    tickers  = universe["Ticker"].tolist()
    print(f"Universe after filters: {len(tickers)} stocks\n")

    # 2. SPX baseline
    alert_closes, next_close = alert_calendar(pd.Timestamp.now(tz="UTC"))
    if benchmark_history is None:
        print("Fetching ^GSPC history...")
        spy_hist = yf.Ticker("^GSPC").history(period="14mo").dropna(subset=["Close"])
    else:
        print("Using validated local SPX.IN history")
        spy_hist = benchmark_history
    spy_last_date = spy_hist.index[-1]
    if spy_last_date.tzinfo is not None:
        spy_last_date = spy_last_date.tz_localize(None)  # yf.Ticker().history() is tz-aware; normalize for safe subtraction

    # 3. Batch-fetch price histories
    histories = fetch_history_batch(tickers, max_workers=args.workers)

    # 4. Compute metrics and group by industry
    print("Computing metrics...")
    csv_lookup = universe.set_index("Ticker").to_dict(orient="index")

    by_industry:  dict[str, list]  = defaultdict(list)
    industry_to_sector: dict[str, str] = {}
    industry_spark_series: dict[str, list] = defaultdict(list)  # per-industry list of per-stock spark_3m arrays
    skipped = 0
    skipped_stale = 0
    supplemental_set = {t["Ticker"] for t in SUPPLEMENTAL_TICKERS}

    for ticker in tickers:
        hist = histories.get(ticker)
        if hist is None:
            skipped += 1
            continue

        # Skip tickers with no fresh data — halted, delisted, or otherwise not
        # currently trading. Detected two ways:
        #  1. Last bar is too many calendar days behind SPY's last bar.
        #  2. Last bar exists (feed still returns a stale cached row) but has
        #     zero volume, the classic signature of a halt day.
        last_date = hist.index[-1]
        if last_date.tzinfo is not None:
            last_date = last_date.tz_localize(None)  # yf.download() batch results are tz-naive; normalize either way
        lag_days  = (spy_last_date - last_date).days
        if lag_days > STALE_MAX_CALENDAR_DAYS:
            skipped += 1
            skipped_stale += 1
            print(f"  Skipping {ticker}: stale data, {lag_days}d behind SPY "
                  f"(last bar {last_date.date()})")
            continue
        last_volume = hist["Volume"].iloc[-1] if "Volume" in hist.columns else None
        if last_volume is not None and not pd.isna(last_volume) and last_volume == 0:
            skipped += 1
            skipped_stale += 1
            print(f"  Skipping {ticker}: zero volume on last bar "
                  f"({last_date.date()}) — likely halted")
            continue

        metrics = compute_metrics(ticker, hist, spy_hist, alert_closes)
        if metrics is None:
            skipped += 1
            continue

        csv_row  = csv_lookup.get(ticker, {})
        industry = str(csv_row.get("Industry", "Unknown")).strip() or "Unknown"
        sector   = str(csv_row.get("Sector",   "Unknown")).strip() or "Unknown"

        # Apply custom industry override if present
        if ticker in INDUSTRY_OVERRIDES:
            industry = INDUSTRY_OVERRIDES[ticker]["industry"]
            sector   = INDUSTRY_OVERRIDES[ticker]["sector"]

        # Numeric passthrough fields
        passthrough: dict = {}
        for col in CSV_PASSTHROUGH:
            val = csv_row.get(col)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                passthrough[col] = None
            else:
                try:
                    passthrough[col] = float(val)
                except (ValueError, TypeError):
                    passthrough[col] = str(val)

        row = {
            "ticker":   ticker,
            "sector":   sector,
            "industry": industry,
            **passthrough,
            **metrics,
        }
        # PctFrom52WkHigh: our own calculation wins; use the CSV feed value only if we couldn't calculate one
        # (e.g. not enough history), so a None from metrics never wipes out the feed value.
        if row.get("PctFrom52WkHigh") is None and passthrough.get("PctFrom52WkHigh") is not None:
            row["PctFrom52WkHigh"] = passthrough["PctFrom52WkHigh"]

        # Merge fundamental fields if available
        fund = fundamentals_cache.get(ticker)
        row["name"] = resolve_company_name(ticker, company_names, csv_row, fund)
        if fund:
            row["eps_this_y_pct"]    = fund.get("eps_this_y_pct")
            row["eps_next_y_pct"]    = fund.get("eps_next_y_pct")
            row["eps_next_5y_pct"]   = fund.get("eps_next_5y_pct")
            row["eps_qoq_pct"]       = fund.get("eps_qoq_pct")
            row["sales_qoq_pct"]     = fund.get("sales_qoq_pct")
            row["profit_margin_pct"] = fund.get("profit_margin_pct")
            row["fwd_pe"]            = fund.get("fwd_pe")
            row["ps_ratio"]          = fund.get("ps_ratio")
            row["peg_ratio"]         = fund.get("peg_ratio")
            row["earnings_date"]     = fund.get("earnings_date")
            # Price-based ratios go stale between weekly fundamental builds. Rescale them from the
            # price Finviz had at scrape time (fund_price) to tonight's close. Non-positive values
            # (negative / no earnings) are left alone. No fund_price (older fundamentals.json) -> unchanged.
            _fund_price = fund.get("fund_price")
            _close_now  = row.get("price")
            if _fund_price and _fund_price > 0 and _close_now and _close_now > 0:
                _scale = _close_now / _fund_price
                for _rk in ("fwd_pe", "ps_ratio", "peg_ratio"):
                    if row[_rk] is not None and row[_rk] > 0:
                        row[_rk] = round(row[_rk] * _scale, 2)
        else:
            row["eps_this_y_pct"]    = None
            row["eps_next_y_pct"]    = None
            row["eps_next_5y_pct"]   = None
            row["eps_qoq_pct"]       = None
            row["sales_qoq_pct"]     = None
            row["profit_margin_pct"] = None
            row["fwd_pe"]            = None
            row["ps_ratio"]          = None
            row["peg_ratio"]         = None
            row["earnings_date"]     = None

        # For supplemental tickers, compute CSV passthrough fields from price history
        if ticker in supplemental_set and ticker in histories:
            hist = histories[ticker]
            hist_clean = hist.dropna(subset=["Close", "Volume"])
            # AvgVol50 — 50-day average volume (excluding today)
            if row.get("AvgVol50") is None and len(hist_clean) >= 2:
                try:
                    avg_vol = hist_clean["Volume"].iloc[-51:-1].mean()
                    if not pd.isna(avg_vol):
                        row["AvgVol50"] = round(float(avg_vol))
                except Exception:
                    pass
            # PctFrom52WkHigh — % below the 52-week high
            if row.get("PctFrom52WkHigh") is None and len(hist_clean) >= 1:
                try:
                    high_52w = hist_clean["High"].iloc[-252:].max()
                    current  = hist_clean["Close"].iloc[-1]
                    if high_52w and high_52w > 0:
                        row["PctFrom52WkHigh"] = round((current / high_52w - 1) * 100, 2)
                except Exception:
                    pass
        # Pull the per-stock spark series out before persisting the row — we only
        # ever want the industry-level average in the output, not one array per
        # stock (that would add 13 floats x every stock x every industry for no
        # reason, since this view never renders a per-stock sparkline).
        spark = row.pop("spark_3m", None)
        if spark is not None:
            industry_spark_series[industry].append(spark)

        by_industry[industry].append(row)
        industry_to_sector[industry] = sector

    print(f"Done: {len(tickers) - skipped} computed, {skipped} skipped "
          f"({skipped_stale} stale/halted)\n")

    # Assign Rank to supplemental tickers based on where their Percentile
    # falls relative to the full universe — CSV-sourced ranks are left untouched.
    if supplemental_set:
        # Collect all rows with a Percentile value
        all_rows = [r for rows in by_industry.values() for r in rows]
        ranked_rows = sorted(
            [r for r in all_rows if r.get("Percentile") is not None],
            key=lambda r: float(r["Percentile"]),
            reverse=True,
        )
        # Build a percentile → rank mapping from CSV-sourced tickers only
        # (use their actual assigned ranks to interpolate where supplementals fit)
        csv_ranked = [(float(r["Percentile"]), float(r["Rank"]))
                      for r in ranked_rows
                      if r["ticker"] not in supplemental_set
                      and r.get("Rank") is not None]
        csv_ranked.sort(key=lambda x: x[1])  # sort by rank ascending

        def interpolate_rank(percentile: float) -> int:
            """Find the rank slot where this percentile would fall."""
            if not csv_ranked:
                return 9999
            # Find neighbouring CSV rows by percentile (higher percentile = lower rank number)
            above = [(pct, rnk) for pct, rnk in csv_ranked if pct >= percentile]
            below = [(pct, rnk) for pct, rnk in csv_ranked if pct <  percentile]
            if above and below:
                # Interpolate between the two nearest neighbours
                a_pct, a_rnk = min(above, key=lambda x: x[0])  # closest above
                b_pct, b_rnk = max(below, key=lambda x: x[0])  # closest below
                if a_pct == b_pct:
                    return int(round(a_rnk))
                t = (percentile - b_pct) / (a_pct - b_pct)
                return int(round(b_rnk + t * (a_rnk - b_rnk)))
            elif above:
                return int(round(min(above, key=lambda x: x[0])[1]))
            else:
                return int(round(max(below, key=lambda x: x[0])[1]))

        for row in all_rows:
            if row["ticker"] in supplemental_set and row.get("Percentile") is not None:
                computed_rank = interpolate_rank(float(row["Percentile"]))
                row["Rank"] = computed_rank
                print(f"  Supplemental {row['ticker']}: Percentile={row['Percentile']}, "
                      f"computed Rank={computed_rank}")

    # Sort stocks within each industry by Rank (ascending)
    for rows in by_industry.values():
        rows.sort(key=lambda r: float(r.get("Rank") or 9999))

    # 5. Column ranges per industry (for bar-width scaling in UI)
    def vrange(rows, key, d_min, d_max):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return [min(vals), max(vals)] if vals else [d_min, d_max]

    column_ranges = {
        industry: {
            "daily":     vrange(rows, "daily",     -10,  10),
            "1w":        vrange(rows, "1w",         -20,  20),
            "1m":        vrange(rows, "1m",          -30,  30),
            "3m":        vrange(rows, "3m",          -40,  40),
            "ytd":       vrange(rows, "ytd",         -50,  50),
            "vs_spy":    vrange(rows, "vs_spy",      -20,  20),
            "vs_spy_3m": vrange(rows, "vs_spy_3m",   -30,  30),
        }
        for industry, rows in by_industry.items()
    }

    # 6. Industry-level summary (for top-level industry cards / sorting)
    def avg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    def avg_dist_ma50(rows):
        vals = [r["dist_ma"]["SMA50"] for r in rows
                if r.get("dist_ma") and r["dist_ma"].get("SMA50") is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    def pct_above_dist_ma(rows, key):
        """% of stocks whose dist_ma[key] is positive (price above that MA)."""
        vals = [r["dist_ma"][key] for r in rows
                if r.get("dist_ma") and r["dist_ma"].get(key) is not None]
        return round(sum(1 for v in vals if v > 0) / len(vals) * 100, 1) if vals else None

    def pct_confirmed_uptrend(rows):
        """% of stocks fully stacked in a stage-2 uptrend: Close > 50SMA > 150SMA > 200SMA."""
        total = hits = 0
        for r in rows:
            mv = r.get("ma_val") or {}
            price = r.get("price")
            s50, s150, s200 = mv.get("SMA50"), mv.get("SMA150"), mv.get("SMA200")
            if None in (price, s50, s150, s200):
                continue
            total += 1
            if price > s50 > s150 > s200:
                hits += 1
        return round(hits / total * 100, 1) if total else None

    def median_rs(rows):
        vals = [float(r["Percentile"]) for r in rows if r.get("Percentile") is not None]
        return round(float(np.median(vals)), 1) if vals else None

    def avg_spark_series(series_list):
        """Elementwise average of one industry's per-stock spark_3m arrays."""
        if not series_list:
            return None
        length = len(series_list[0])
        out = []
        for i in range(length):
            vals = [s[i] for s in series_list if i < len(s) and s[i] is not None]
            out.append(round(sum(vals) / len(vals), 2) if vals else None)
        return out

    # Universe-wide clip cutoffs (see INDUSTRY_CLIP_PCT): one (low, high) pair per vs-SPY field, taken over every
    # stock that survived the filters. Per field because 12M returns are spread far wider than 1M ones.
    CLIP_KEYS = ("vs_spy", "vs_spy_3m", "vs_spy_6m", "vs_spy_12m")

    def _finite(v):
        return v is not None and bool(np.isfinite(v))

    clip_bounds: dict[str, tuple[float, float]] = {}
    if INDUSTRY_CLIP_PCT:
        _clip_universe = [r for rows in by_industry.values() for r in rows]
        for _k in CLIP_KEYS:
            _vals = [r[_k] for r in _clip_universe if _finite(r.get(_k))]
            if len(_vals) >= INDUSTRY_CLIP_MIN_N:
                clip_bounds[_k] = (float(np.percentile(_vals, INDUSTRY_CLIP_PCT[0])),
                                   float(np.percentile(_vals, INDUSTRY_CLIP_PCT[1])))
        if clip_bounds:
            print("Industry clip cutoffs (p%s / p%s of all stocks): " % INDUSTRY_CLIP_PCT +
                  ", ".join(f"{k} [{lo:+.1f}, {hi:+.1f}]" for k, (lo, hi) in clip_bounds.items()))

    def soft_cap(v, b):
        """Full credit between the cutoffs; past either one, only INDUSTRY_CLIP_CREDIT of the extra counts."""
        lo, hi = b
        if v > hi:
            return hi + INDUSTRY_CLIP_CREDIT * (v - hi)
        if v < lo:
            return lo + INDUSTRY_CLIP_CREDIT * (v - lo)
        return v

    def avg_clipped(rows, key):
        """Like avg(), but each stock's value is first soft-capped at the universe cutoffs for that field."""
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        b = clip_bounds.get(key)
        if b:
            vals = [soft_cap(v, b) for v in vals]
        return round(sum(vals) / len(vals), 2)

    industry_summary = {
        industry: {
            "sector":          industry_to_sector[industry],
            "stock_count":     len(rows),
            "median_rs_pct":   median_rs(rows),
            "avg_daily":       avg(rows, "daily"),
            "avg_1w":          avg(rows, "1w"),
            "avg_1m":          avg(rows, "1m"),
            "avg_3m":          avg(rows, "3m"),
            "avg_ytd":         avg(rows, "ytd"),
            "avg_vs_spy":      avg(rows, "vs_spy"),
            "avg_vs_spy_3m":   avg(rows, "vs_spy_3m"),
            "avg_6m":           avg(rows, "6m"),
            "avg_1y":           avg(rows, "1y"),
            "avg_vs_spy_6m":   avg(rows, "vs_spy_6m"),
            "avg_vs_spy_12m":  avg(rows, "vs_spy_12m"),
            # clipped versions (outlier-limited): these drive the rank blend and rs_1m / rs_3m / rs_6m
            "avg_vs_spy_clip":      avg_clipped(rows, "vs_spy"),
            "avg_vs_spy_3m_clip":   avg_clipped(rows, "vs_spy_3m"),
            "avg_vs_spy_6m_clip":   avg_clipped(rows, "vs_spy_6m"),
            "avg_vs_spy_12m_clip":  avg_clipped(rows, "vs_spy_12m"),
            "avg_dist_ma50":  avg_dist_ma50(rows),
            "pct_confirmed_uptrend": pct_confirmed_uptrend(rows),
            "pct_above_50sma":       pct_above_dist_ma(rows, "SMA50"),
            "pct_above_21ema":       pct_above_dist_ma(rows, "EMA21"),
            "spark_3m":        avg_spark_series(industry_spark_series.get(industry, [])),
        }
        for industry, rows in by_industry.items()
    }

    # 7. Compute industry RS ratings from vs_spy performance
    def ind_rs_thresholds(val, thresholds):
        if val is None:
            return None
        def f_interp(v, hi_v, lo_v, hi_r, lo_r):
            if hi_v == lo_v: return hi_r
            t = (v - lo_v) / (hi_v - lo_v)
            return min(99, max(1, round(lo_r + t * (hi_r - lo_r))))
        if val >= thresholds[0][0]: return 99
        if val <= thresholds[-1][0]: return 1
        for i in range(len(thresholds) - 1):
            hi_v, hi_r = thresholds[i]
            lo_v, lo_r = thresholds[i + 1]
            if val >= lo_v:
                return f_interp(val, hi_v, lo_v, hi_r, lo_r)
        return 1

    RS_THRESHOLDS_1M  = [(31.9,99),(16.9,95),(9.5,90),(4.6,80),(0.9,70),(-0.2,60),(-2.1,50),(-3.5,40),(-4.5,30),(-5.9,20),(-8.6,10),(-20.5,1)]
    assign_industry_rs_percentiles(industry_summary)
    for ind, s in industry_summary.items():
        s["rs_1m"]  = ind_rs_thresholds(s.get("avg_vs_spy_clip"),    RS_THRESHOLDS_1M)
        raw_pct = industry_rs_map.get(ind)
        s["rs_12m"] = int(round(raw_pct)) if raw_pct is not None else None

    # 8. Market-wide MA breadth as of 1 / 5 trading bars ago (hover comparison on the market-page cards).
    # Counts mirror market.js renderMarketMA exactly, using each stock's dist_ma at the earlier bar:
    #   5 SMA / 21 EMA cards: above = above that MA AND above the 50 SMA; total = every stock that had a bar then
    #                         (below = total - above, same as the card)
    #   50 SMA / 200 SMA cards: above = dist > 0, below = dist <= 0, over stocks where that MA exists; total = above + below
    ma_breadth_prev = build_ma_breadth_prev(
        [r for rows in by_industry.values() for r in rows], spy_hist
    )

    # Report coverage explicitly: missing names remain null, not fake names.
    named = sum(bool(row.get("name")) for rows in by_industry.values() for row in rows)
    total = sum(len(rows) for rows in by_industry.values())
    print(f"Company name coverage: {named}/{total} stocks")

    # Assemble the snapshot
    snapshot = {
        "next_session_close": int(next_close.timestamp() * 1000),
        "pattern_closes": {tf: int(stamp.timestamp() * 1000) for tf, stamp in alert_closes.items()},
        "built_at":         datetime.utcnow().isoformat() + "Z",
        "by_industry":      dict(by_industry),
        "column_ranges":    column_ranges,
        "industry_summary": industry_summary,
        "industry_rs_3m_6m_percentiles": True,
        "ma_breadth_prev":  ma_breadth_prev,
    }

    # 9. Build industries list with self-computed rank/percentile
    # Blend score: 50% 3m / 25% 1m / 15% 6m / 10% 12m vs SPX
    def blend_score(s):
        v3  = s.get("avg_vs_spy_3m_clip")
        v1  = s.get("avg_vs_spy_clip")
        v6  = s.get("avg_vs_spy_6m_clip")
        v12 = s.get("avg_vs_spy_12m_clip")
        if v3 is None and v1 is None and v6 is None and v12 is None:
            return None
        return round(
            (v3  or 0) * 0.50 +
            (v1  or 0) * 0.25 +
            (v6  or 0) * 0.15 +
            (v12 or 0) * 0.10,
            4
        )

    scored = [
        (industry, blend_score(s))
        for industry, s in industry_summary.items()
    ]
    scored.sort(key=lambda x: x[1] if x[1] is not None else float("-inf"), reverse=True)

    total_industries = len(scored)
    industries_list = []
    for rank_idx, (industry, score) in enumerate(scored, start=1):
        percentile = round((1 - (rank_idx - 1) / max(total_industries - 1, 1)) * 99)
        industries_list.append({
            "rank":        rank_idx,
            "industry":    industry,
            "sector":      industry_to_sector.get(industry, ""),
            "percentile":  percentile,
            "blend_score": score,
        })

    print(f"Computed ranks for {len(industries_list)} industries (50% 3M / 25% 1M / 15% 6M / 10% 12M vs SPX, stock returns soft-capped at p{INDUSTRY_CLIP_PCT[0]}/p{INDUSTRY_CLIP_PCT[1]}, {INDUSTRY_CLIP_CREDIT:.0%} credit beyond)" if INDUSTRY_CLIP_PCT and clip_bounds else f"Computed ranks for {len(industries_list)} industries (50% 3M / 25% 1M / 15% 6M / 10% 12M vs SPX, no clipping)")

    def write_json(filename, obj):
        path = os.path.join(args.out_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sanitize(obj), f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        size_kb = os.path.getsize(path) / 1024
        print(f"Wrote {path} ({size_kb:.0f} KB)")

    write_json("snapshot.json", snapshot)
    write_json("industries.json", {"built_at": datetime.utcnow().isoformat() + "Z", "industries": industries_list})
    print("\nAll done.")


if __name__ == "__main__":
    main()
