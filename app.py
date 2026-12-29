import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import plotly.graph_objects as go
import numpy as np
from datetime import datetime, date, timedelta, timezone
from typing import Dict, List, Optional, Tuple, Any
from plotly.subplots import make_subplots
import os
import joblib

try:
    from zoneinfo import ZoneInfo
    WIB_TZ = ZoneInfo("Asia/Jakarta")
except Exception:
    WIB_TZ = timezone(timedelta(hours=7))

# ========== PAGE CONFIG WAJIB PALING ATAS ==========
st.set_page_config(
    layout="wide",
    page_title="Smart Market Dashboard",
    page_icon="📊",
    menu_items={'Get Help': None, 'Report a bug': None, 'About': None}
)

# ========== PORTFOLIO OPTIMIZER ==========
try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# ========== DETEKSI ENVIRONMENT ==========
IS_CLOUD = (
    os.environ.get('STREAMLIT_SHARING_MODE', '').lower() == 'sharing'
    or os.path.exists('/mount/src')
)

# ========== IMPORT OPSIONAL ==========
try:
    from sklearn.ensemble import RandomForestClassifier
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ========== KONSTANTA ==========
if IS_CLOUD:
    DATA_PERIOD = "6mo"
    MAX_CHART_POINTS = 150
    CACHE_TTL = 300
    SCANNER_CACHE_TTL = 900
else:
    DATA_PERIOD = "2y"
    MAX_CHART_POINTS = 500
    CACHE_TTL = 600
    SCANNER_CACHE_TTL = 1800

TIMEFRAMES = {"1d": "1d", "1wk": "1wk", "1mo": "1mo"}
DEFAULT_TICKER = "^JKSE"
IHSG_BLUE_CHIPS = [
    "BBRI.JK", "BBCA.JK", "BMRI.JK", "TLKM.JK", "ASII.JK",
    "ADRO.JK", "ANTM.JK", "MDKA.JK", "UNTR.JK", "ICBP.JK",
    "INDF.JK", "UNVR.JK", "SMGR.JK", "CPIN.JK", "JPFA.JK"
]
VOLUME_SPIKE_THRESHOLD = 1.8
BREAKOUT_COOLDOWN_HOURS = 24
VOLUME_SPIKE_COOLDOWN_HOURS = 6
BREAKOUT_ATR_MULT = 0.5
BREAKOUT_MIN_PCT = 0.005
ATR_STOP_MULT = 2.0
MAX_RISK_PCT_WARNING = 2.0
IDX_MIN_PRICE = 50.0
MAX_SL_DISTANCE_PCT = 0.15
BUY_FEE_IDX = 0.0015
SELL_FEE_IDX = 0.0025
FALLBACK_USD_IDR = 18400.0

SECTOR_MAP = {
    "Bank": ["BBRI", "BMRI", "BBCA", "BBNI", "BRIS"],
    "Mining": ["ADRO", "ITMG", "ANTM", "MDKA", "MBMA", "INCO", "PTBA", "AMMN"],
    "Telco": ["TLKM", "EXCL", "ISAT"],
    "Consumer": ["ICBP", "INDF", "UNVR", "CPIN", "JPFA", "KLBF", "MYOR"],
    "Auto": ["ASII"],
    "Cement": ["SMGR"],
    "Energy": ["UNTR", "MEDC", "PGAS"],
}
SECTOR_TICKERS = {
    sector: [f"{code}.JK" for code in codes]
    for sector, codes in SECTOR_MAP.items()
}


# ========== HELPER: TIMEFRAME-AWARE LOOKBACK & FORWARD ==========
def get_lookback_window(timeframe: str) -> int:
    return {"1d": 20, "1wk": 12, "1mo": 6}.get(timeframe, 20)


def get_forward_days(timeframe: str) -> int:
    return {"1d": 5, "1wk": 4, "1mo": 1}.get(timeframe, 5)


# ========== SESSION STATE ==========
if 'last_resistance' not in st.session_state:
    st.session_state.last_resistance = None
if 'last_breakout_notify_time' not in st.session_state:
    st.session_state.last_breakout_notify_time = None
if 'last_volume_notify_time' not in st.session_state:
    st.session_state.last_volume_notify_time = None
if 'portfolio' not in st.session_state:
    st.session_state.portfolio = []
if 'user_volume_spike_threshold' not in st.session_state:
    st.session_state.user_volume_spike_threshold = VOLUME_SPIKE_THRESHOLD
if 'user_breakout_cooldown_hours' not in st.session_state:
    st.session_state.user_breakout_cooldown_hours = BREAKOUT_COOLDOWN_HOURS
if 'user_volume_cooldown_hours' not in st.session_state:
    st.session_state.user_volume_cooldown_hours = VOLUME_SPIKE_COOLDOWN_HOURS
if 'global_ml_model' not in st.session_state:
    st.session_state.global_ml_model = None
if 'global_feature_names' not in st.session_state:
    st.session_state.global_feature_names = []
if '_last_ticker' not in st.session_state:
    st.session_state._last_ticker = None
if '_last_timeframe' not in st.session_state:
    st.session_state._last_timeframe = None


# ========== FUNGSI BANTU ==========
def safe_last(series, default=0.0):
    if series is None:
        return default
    if isinstance(series, pd.DataFrame):
        if series.empty:
            return default
        if series.shape[1] > 1:
            series = series.iloc[:, 0]
        else:
            try:
                series = series.squeeze()
            except Exception:
                return default
    if isinstance(series, pd.Series):
        if len(series) == 0:
            return default
        val = series.iloc[-1]
        if pd.isna(val):
            return default
        return val
    if isinstance(series, (int, float, np.integer, np.floating)):
        return default if pd.isna(series) else series
    return default


def safe_mean(series, default=0.0):
    if series is None:
        return default
    if isinstance(series, pd.DataFrame):
        if series.empty:
            return default
        series = series.squeeze()
    if isinstance(series, pd.Series):
        if len(series) == 0:
            return default
        val = series.mean()
        return default if pd.isna(val) else val
    if isinstance(series, (int, float, np.integer, np.floating)):
        return default if pd.isna(series) else series
    return default


def has_volume(volume) -> bool:
    return volume is not None and isinstance(volume, pd.Series) and volume.sum() > 0


def safe_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def wib_today() -> date:
    return datetime.now(WIB_TZ).date()


def is_index_ticker(ticker: str) -> bool:
    return bool(ticker) and ticker.strip().startswith('^')


def is_idx_stock(ticker: str) -> bool:
    t = (ticker or '').strip().upper()
    return t.endswith('.JK') and not t.startswith('^')


def format_compact_number(val: float, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    abs_val = abs(float(val))
    sign = "-" if val < 0 else ""
    if abs_val >= 1e12:
        return f"{sign}{abs_val/1e12:.{decimals}f}T"
    if abs_val >= 1e9:
        return f"{sign}{abs_val/1e9:.{decimals}f}B"
    if abs_val >= 1e6:
        return f"{sign}{abs_val/1e6:.{decimals}f}M"
    if abs_val >= 1e3:
        return f"{sign}{abs_val/1e3:.{decimals}f}K"
    return f"{float(val):,.{decimals}f}"


def format_price(val: float, ticker: str = "", with_currency: bool = True) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    if is_idx_stock(ticker):
        return f"Rp {val:,.0f}" if with_currency else f"{val:,.0f}"
    return f"{val:,.2f}"


def fix_ticker(ticker: str) -> str:
    ticker = (ticker or '').strip().upper()
    if not ticker or ticker in ("NAN", "NONE", "NULL"):
        return ""
    if ticker.startswith('^') or ticker.endswith('.JK'):
        return ticker
    return ticker + '.JK'


def upsert_portfolio_position(ticker: str, entry_date: str, entry_price: float,
                              shares: int, buy_fee: float = BUY_FEE_IDX) -> str:
    if not ticker or entry_price <= 0 or shares <= 0:
        return "invalid"
    net_entry_price = float(entry_price) * (1.0 + buy_fee)
    for item in st.session_state.portfolio:
        if item['ticker'] == ticker:
            old_shares = int(item['shares'])
            old_cost = float(item['entry_price']) * old_shares
            new_cost = net_entry_price * int(shares)
            total_shares = old_shares + int(shares)
            if total_shares <= 0:
                return "invalid"
            item['entry_price'] = round((old_cost + new_cost) / total_shares, 2)
            item['shares'] = total_shares
            item['entry_date'] = entry_date
            return "averaged"
    st.session_state.portfolio.append({
        'ticker': ticker,
        'entry_date': entry_date,
        'entry_price': round(net_entry_price, 2),
        'shares': int(shares)
    })
    return "added"


# ========== FRAKSI HARGA BEI ==========
def get_idx_tick_size(price: float) -> int:
    if price < 200:
        return 1
    elif price < 500:
        return 2
    elif price < 2000:
        return 5
    elif price < 5000:
        return 10
    return 25


def round_idx_tick(price: float, ticker: str = "", mode: str = "nearest") -> float:
    if price is None or pd.isna(price) or price <= 0:
        return 0.0
    if ticker and not ticker.upper().endswith(".JK"):
        return round(float(price), 2)
    tick = get_idx_tick_size(float(price))
    if mode == "floor":
        return float(np.floor(price / tick) * tick)
    elif mode == "ceil":
        return float(np.ceil(price / tick) * tick)
    return float(round(price / tick) * tick)


# ========== UNIFIED TICKER INFO & CURRENCY NORMALIZATION ==========
def _safe_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (pd.isna(f) or not np.isfinite(f)) else f
    except (TypeError, ValueError):
        return None


def _extract_div_yield_pct(info: Dict[str, Any]) -> Optional[float]:
    tady = _safe_float(info.get("trailingAnnualDividendYield"))
    if tady is not None and 0 <= tady < 1.0:
        return tady * 100.0
    div_rate = _safe_float(info.get("dividendRate"))
    ref_price = (
        _safe_float(info.get("currentPrice"))
        or _safe_float(info.get("regularMarketPrice"))
        or _safe_float(info.get("previousClose"))
    )
    if div_rate is not None and ref_price is not None and ref_price > 0 and div_rate >= 0:
        return (div_rate / ref_price) * 100.0
    dy = _safe_float(info.get("dividendYield"))
    return dy


@st.cache_data(ttl=CACHE_TTL, max_entries=15, show_spinner=False)
def get_fx_rate(from_curr: str, to_curr: str) -> Optional[float]:
    fc = (from_curr or "").strip().upper()
    tc = (to_curr or "").strip().upper()
    if not fc or not tc:
        return None
    if fc == tc:
        return 1.0
    try:
        pair = f"{fc}{tc}=X"
df = yf.download(pair, period="5d", interval="1d", progress=False, auto_adjust=False)
if df is None or df.empty:
return FALLBACK_USD_IDR if (fc == "USD" and tc == "IDR") else None
if isinstance(df.columns, pd.MultiIndex):
df.columns = df.columns.get_level_values(0)
if 'Close' not in df.columns:
return FALLBACK_USD_IDR if (fc == "USD" and tc == "IDR") else None
close = df['Close']
if isinstance(close, pd.DataFrame):
close = close.iloc[:, 0]
close = close.dropna()
if close.empty:
return FALLBACK_USD_IDR if (fc == "USD" and tc == "IDR") else None
rate = _safe_float(close.iloc[-1])
if rate is not None and rate > 0:
return rate
return FALLBACK_USD_IDR if (fc == "USD" and tc == "IDR") else None
except Exception:
return FALLBACK_USD_IDR if (fc == "USD" and tc == "IDR") else None
def _normalize_valuation_ratio(raw_val: Optional[float], trade_curr: str,
fin_curr: str, fx_rate: Optional[float],
min_plausible: float = 0.05) -> Tuple[Optional[float], bool]:
"""
Mendeteksi dan mengoreksi rasio valuasi Yahoo Finance (PBV/PER) yang
terdistorsi akibat perbedaan mata uang perdagangan (misal IDR) dan
mata uang laporan keuangan (misal USD pada MBMA, ADRO, ITMG, INCO).
"""
if raw_val is None:
return None, False
tc = (trade_curr or "").strip().upper()
fc = (fin_curr or "").strip().upper()
if not tc or not fc or tc == fc:
return raw_val, False
effective_fx = fx_rate
if (effective_fx is None or effective_fx <= 10.0) and fc == "USD" and tc == "IDR":
effective_fx = FALLBACK_USD_IDR
if abs(raw_val) > 100.0:
if effective_fx is not None and effective_fx > 10.0:
converted = raw_val / effective_fx
if abs(converted) >= min_plausible:
return converted, True
elif abs(raw_val) > 500.0:
return None, True
return raw_val, False
@st.cache_data(ttl=21600, show_spinner=False, max_entries=30)
def get_ticker_info(ticker: str) -> Dict[str, Any]:
if not ticker or is_index_ticker(ticker):
return {}
try:
info = yf.Ticker(ticker).info
return info if isinstance(info, dict) and len(info) > 0 else {}
except Exception:
return {}
def get_fundamental_summary(ticker: str) -> Dict[str, Any]:
info = get_ticker_info(ticker)
if not info:
return {}
trade_curr = (info.get("currency") or "").strip().upper()
fin_curr = (info.get("financialCurrency") or "").strip().upper()
fx_rate = get_fx_rate(fin_curr, trade_curr) if (trade_curr and fin_curr and trade_curr != fin_curr) else None
if fx_rate is None and fin_curr == "USD" and trade_curr == "IDR":
fx_rate = FALLBACK_USD_IDR
raw_per = _safe_float(info.get("trailingPE"))
raw_pbv = _safe_float(info.get("priceToBook"))
per, per_fx = _normalize_valuation_ratio(raw_per, trade_curr, fin_curr, fx_rate, min_plausible=0.1)
pbv, pbv_fx = _normalize_valuation_ratio(raw_pbv, trade_curr, fin_curr, fx_rate, min_plausible=0.05)
roe = _safe_float(info.get("returnOnEquity"))
eg = _safe_float(info.get("earningsGrowth"))
rg = _safe_float(info.get("revenueGrowth"))
pm = _safe_float(info.get("profitMargins"))
return {
"PER": per,
"PBV": pbv,
"MarketCap": _safe_float(info.get("marketCap")),
"DivYield": _extract_div_yield_pct(info),
"ROE": (roe * 100.0) if roe is not None else None,
"EarningsGrowth": (eg * 100.0) if eg is not None else None,
"RevenueGrowth": (rg * 100.0) if rg is not None else None,
"ProfitMargin": (pm * 100.0) if pm is not None else None,
"TradeCurrency": trade_curr,
"FinancialCurrency": fin_curr,
"FXRate": fx_rate,
"FXAdjusted": bool(per_fx or pbv_fx),
}
def evaluate_fundamental_adjustment(fund: Dict[str, Any]) -> Tuple[float, str]:
if not fund:
return 0.0, "ℹ️ Data fundamental tidak tersedia (menggunakan 100% teknikal & ML)."
per = fund.get("PER")
pbv = fund.get("PBV")
roe = fund.get("ROE")
eg = fund.get("EarningsGrowth")
rg = fund.get("RevenueGrowth")
fx_adj = fund.get("FXAdjusted", False)
fin_curr = fund.get("FinancialCurrency") or ""
trade_curr = fund.get("TradeCurrency") or ""
fx_note = f" (kurs {fin_curr}/{trade_curr} disesuaikan)" if fx_adj and fin_curr and trade_curr else ""
if per is not None and per <= 0:
return -10.0, f"⚠️ Fundamental Lemah: Perusahaan tercatat rugi (PER negatif){fx_note}, skor dikurangi 10%."
high_eg = eg is not None and eg >= 20.0
high_rg = rg is not None and rg >= 15.0
strong_growth = high_eg or high_rg
if pbv is not None and pbv > 8.0:
if roe is None:
if strong_growth:
return 3.0, f"🚀 Valuasi tinggi (PBV {pbv:.2f}x) ditopang pertumbuhan kuat{fx_note}, skor ditambah 3%."
return 0.0, f"ℹ️ PBV tinggi ({pbv:.2f}x) tetapi data ROE tidak tersedia{fx_note} — tidak ada penalti."
if roe < 5.0:
return -5.0, f"⚠️ Valuasi Mahal: PBV {pbv:.2f}x tinggi dengan ROE {roe:.2f}% rendah{fx_note}, skor dikurangi 5%."
if roe >= 10.0 and strong_growth:
return 3.0, f"🚀 Growth Stock Solid: PBV {pbv:.2f}x dengan ROE {roe:.2f}% & pertumbuhan kuat{fx_note}, skor ditambah 3%."
return 0.0, f"✅ Valuasi tinggi (PBV {pbv:.2f}x) tapi ROE {roe:.2f}% sehat{fx_note} — dianggap wajar (growth)."
if per is not None and 0 < per <= 15.0 and pbv is not None and 0 < pbv <= 2.0:
return 5.0, f"✅ Fundamental Sehat & Murah (PER ≤ 15, PBV ≤ 2){fx_note}, skor ditambah 5%."
if roe is not None and roe >= 10.0 and strong_growth:
return 5.0, f"🚀 Fundamental Growth Kuat (ROE {roe:.1f}% & pertumbuhan laba/pendapatan tinggi){fx_note}, skor ditambah 5%."
if strong_growth and (roe is None or roe >= 5.0):
return 3.0, f"📈 Pertumbuhan Positif (Earnings/Revenue Growth tinggi){fx_note}, skor ditambah 3%."
return 0.0, f"✅ Fundamental Netral / Wajar{fx_note}."

========== DETEKSI JEBAKAN UPPER WICK / BULL TRAP ==========

def detect_upper_wick_trap(df: pd.DataFrame) -> Dict[str, Any]:
empty = {
"is_trap": False, "upper_wick_pct": 0.0, "volume_ratio": 0.0,
"near_resistance": False, "upper_wick": 0.0, "candle_range": 0.0
}
if df is None or df.empty:
return empty
try:
last = df.iloc[-1]
high = float(last['High'])
low = float(last['Low'])
close = float(last['Close'])
open_price = float(last['Open']) if 'Open' in df.columns else close
if any(pd.isna(v) for v in (high, low, close, open_price)) or high <= low:
return empty
candle_range = high - low
upper_wick = high - max(open_price, close)
upper_wick_pct = upper_wick / candle_range if candle_range > 0 else 0.0
volume_ratio = 0.0
if 'Volume' in df.columns and 'Volume_MA' in df.columns:
vol_ma = safe_last(df['Volume_MA'], 0.0)
if vol_ma > 0:
vol_val = float(last.get('Volume', 0))
if not pd.isna(vol_val):
volume_ratio = vol_val / vol_ma
near_resistance = False
if 'resistance' in df.columns:
res = safe_last(df['resistance'], 0.0)
if res > 0 and (high >= res * 0.99 or close >= res * 0.985):
near_resistance = True
is_trap = (upper_wick_pct >= 0.50) and (volume_ratio >= 1.5 or near_resistance)
return {
"is_trap": bool(is_trap),
"upper_wick_pct": upper_wick_pct * 100.0,
"volume_ratio": round(volume_ratio, 2),
"near_resistance": near_resistance,
"upper_wick": upper_wick,
"candle_range": candle_range,
}
except Exception:
return empty

========== RADAR BERITA EKONOMI INDONESIA (GOOGLE NEWS RSS) ==========

@st.cache_data(ttl=1800, show_spinner=False, max_entries=25)
def get_indo_stock_news(ticker_str: str) -> List[Dict[str, str]]:
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
clean_code = ticker_str.replace(".JK", "").replace("^", "").strip().upper()
if not clean_code or ticker_str.strip().startswith("^"):
return []
query = f'"{clean_code}" saham (site:kontan.co.id OR site:cnbcindonesia.com OR site:bisnis.com OR site:katadata.co.id)'
url = f"google.com{urllib.parse.quote(query)}&hl=id&gl=ID&ceid=ID:id"
pos_words = ["dividen", "laba naik", "tumbuh", "buyback", "akuisisi", "untung", "rekor", "ekspansi", "melonjak"]
neg_words = ["rugi", "anjlok", "suspensi", "msci", "gugat", "utang", "turun", "koreksi", "delisting", "arb"]
results = []
try:
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=5) as resp:
xml_data = resp.read()
root = ET.fromstring(xml_data)
for item in root.findall("./channel/item")[:5]:
title = item.findtext("title") or ""
link = item.findtext("link") or ""
pub_date = (item.findtext("pubDate") or "")[:16]
title_lower = title.lower()
if any(w in title_lower for w in neg_words):
sentiment = "🔴 Waspada"
elif any(w in title_lower for w in pos_words):
sentiment = "🟢 Positif"
else:
sentiment = "⚪ Netral"
results.append({"title": title, "link": link, "date": pub_date, "sentiment": sentiment})
except Exception:
return []
return results

========== BREAKOUT CONFIRMATION (with Bull Trap Awareness) ==========

def breakout_status(df: pd.DataFrame) -> Dict[str, Any]:
if df is None or df.empty or len(df) < 2:
return {"state": "no_data", "excess": 0.0, "threshold": 0.0}
last_close = safe_last(df['Close'])
prev_resistance = df['resistance'].iloc[-2]
if prev_resistance is None or pd.isna(prev_resistance) or prev_resistance <= 0:
return {"state": "no_data", "excess": 0.0, "threshold": 0.0}
atr = safe_last(df['ATR'], 0.0) if 'ATR' in df.columns else 0.0
threshold = max(
prev_resistance * BREAKOUT_MIN_PCT,
BREAKOUT_ATR_MULT * atr if atr > 0 else 0.0
)
excess = last_close - prev_resistance
if excess > threshold:
trap_info = detect_upper_wick_trap(df)
if trap_info.get("is_trap"):
return {
"state": "bull_trap", "excess": excess, "threshold": threshold,
"excess_pct": excess / prev_resistance * 100,
"resistance": prev_resistance, "atr": atr,
"upper_wick_pct": trap_info.get("upper_wick_pct", 0.0),
"volume_ratio": trap_info.get("volume_ratio", 0.0),
}
return {
"state": "confirmed", "excess": excess, "threshold": threshold,
"excess_pct": excess / prev_resistance * 100,
"resistance": prev_resistance, "atr": atr
}
elif excess > 0:
return {
"state": "pending", "excess": excess, "threshold": threshold,
"excess_pct": excess / prev_resistance * 100,
"resistance": prev_resistance, "atr": atr
}
else:
return {
"state": "none", "excess": excess, "threshold": threshold,
"resistance": prev_resistance, "atr": atr
}
def should_notify_breakout(current_price: float, resistance: float,
atr: float = 0.0, min_pct: float = BREAKOUT_MIN_PCT) -> bool:
if resistance is None or pd.isna(resistance) or resistance <= 0:
return False
if current_price is None or pd.isna(current_price):
return False
threshold = max(resistance * min_pct, BREAKOUT_ATR_MULT * atr if atr > 0 else 0.0)
if current_price <= resistance + threshold:
return False
if st.session_state.last_resistance is None:
return True
if resistance > st.session_state.last_resistance:
return True
if resistance < st.session_state.last_resistance * 0.99:
return True
if st.session_state.last_breakout_notify_time is None:
return True
cooldown = timedelta(hours=st.session_state.user_breakout_cooldown_hours)
return datetime.now() - st.session_state.last_breakout_notify_time > cooldown
def should_notify_volume_spike(volume_ratio: float) -> bool:
if volume_ratio is None or pd.isna(volume_ratio):
return False
if volume_ratio <= st.session_state.user_volume_spike_threshold:
return False
if st.session_state.last_volume_notify_time is None:
return True
cooldown = timedelta(hours=st.session_state.user_volume_cooldown_hours)
return datetime.now() - st.session_state.last_volume_notify_time > cooldown
def show_notification(message: str, type: str = "toast", icon: str = "ℹ️"):
if type == "toast" and hasattr(st, 'toast'):
st.toast(message, icon=icon)
else:
if type == "success":
st.success(message)
elif type == "warning":
st.warning(message)
elif type == "info":
st.info(message)
else:
st.info(message)

========== FUNDAMENTAL DETAILS ==========

def get_fundamental_details(ticker: str) -> Dict[str, Any]:
info = get_ticker_info(ticker)
if not info:
return {}
trade_curr = (info.get("currency") or "").strip().upper()
fin_curr = (info.get("financialCurrency") or "").strip().upper()
fx_rate = get_fx_rate(fin_curr, trade_curr) if (trade_curr and fin_curr and trade_curr != fin_curr) else None
if fx_rate is None and fin_curr == "USD" and trade_curr == "IDR":
fx_rate = FALLBACK_USD_IDR
raw_pe = _safe_float(info.get('trailingPE'))
raw_pb = _safe_float(info.get('priceToBook'))
pe, pe_fx = _normalize_valuation_ratio(raw_pe, trade_curr, fin_curr, fx_rate, min_plausible=0.1)
pb, pb_fx = _normalize_valuation_ratio(raw_pb, trade_curr, fin_curr, fx_rate, min_plausible=0.05)
return {
'pe': pe,
'pb': pb,
'div_yield_pct': _extract_div_yield_pct(info),
'market_cap': _safe_float(info.get('marketCap')),
'sector': info.get('sector'),
'roa': _safe_float(info.get('returnOnAssets')),
'roe': _safe_float(info.get('returnOnEquity')),
'debt_to_equity': _safe_float(info.get('debtToEquity')),
'profit_margin': _safe_float(info.get('profitMargins')),
'revenue_growth': _safe_float(info.get('revenueGrowth')),
'earnings_growth': _safe_float(info.get('earningsGrowth')),
'trade_currency': trade_curr,
'financial_currency': fin_curr,
'fx_rate': fx_rate,
'fx_adjusted': bool(pe_fx or pb_fx),
}
@st.cache_data(ttl=43200, show_spinner=False)
def check_upcoming_corporate_event(ticker: str) -> Optional[str]:
if not ticker or not ticker.upper().endswith(".JK"):
return None
try:
cal = yf.Ticker(ticker).calendar
if isinstance(cal, pd.DataFrame):
if cal.empty:
return None
try:
cal = cal.iloc[0].to_dict()
except Exception:
return None
if not isinstance(cal, dict) or len(cal) == 0:
return None
today = wib_today()
alerts = []
for key_label, label_id in [("Ex-Dividend Date", "Ex-Date Dividen"),
("Earnings Date", "Rilis Laporan Keuangan")]:
val = cal.get(key_label)
if val is None:
continue
target_dt = val[0] if isinstance(val, (list, tuple)) and len(val) > 0 else val
if hasattr(target_dt, "date"):
target_dt = target_dt.date()
if isinstance(target_dt, date):
diff_days = (target_dt - today).days
if 0 <= diff_days <= 7:
alerts.append(
f"{label_id} ({target_dt.strftime('%d %b %Y')}, {diff_days} hari lagi)"
)
if alerts:
return ("⚠️ Waspada Corporate Action: Mendekati " + " & ".join(alerts)
+ " — perhatikan potensi volatilitas / dividend trap.")
return None
except Exception:
return None
def get_ticker_sector(ticker: str) -> Optional[str]:
t_clean = ticker.replace(".JK", "").replace("^", "").upper()
for sector, stocks in SECTOR_MAP.items():
if t_clean in stocks:
return sector
return None

========== AI MODERN: ADX REGIME + XAI + DYNAMIC SIZING ==========

def detect_market_regime(df: pd.DataFrame) -> Dict[str, Any]:
if df is None or len(df) < 20:
return {
"regime": "Unknown", "adx": 0.0, "adj": 0.0,
"desc": "ℹ️ Data belum cukup untuk hitung ADX."
}
try:
adx_series = ta.trend.ADXIndicator(
high=df['High'], low=df['Low'], close=df['Close'], window=14
).adx()
adx_val = float(safe_last(adx_series, 0.0))
except Exception:
adx_val = 0.0
if adx_val >= 25.0:
return {
"regime": "Trending Kuat", "adx": adx_val, "adj": 3.0,
"desc": f"🔥 Rezim Trending Kuat (ADX {adx_val:.1f}): Tren terarah jelas, sinyal breakout/trend lebih valid (+3%)."
}
elif adx_val < 20.0:
return {
"regime": "Sideways / Konsolidasi", "adx": adx_val, "adj": -4.0,
"desc": f"⚠️ Rezim Sideways (ADX {adx_val:.1f}): Pasar mendatar, waspadai false breakout (-4%)."
}
else:
return {
"regime": "Transisi Tren", "adx": adx_val, "adj": 0.0,
"desc": f"⚖️ Rezim Transisi (ADX {adx_val:.1f}): Momentum tren mulai terbentuk."
}
def generate_xai_explanation(breakdown: Dict[str, float], macro_status: str,
fund_adj: float = 0.0, regime_adj: float = 0.0,
trap_adj: float = 0.0) -> List[str]:
comp_map = {
"Rule Engine": breakdown.get("rule", 50.0),
"ML Model": breakdown.get("ml", 50.0),
"Smart Money": breakdown.get("smart", 50.0),
"Momentum Reward": breakdown.get("reward", 50.0),
}
sorted_comp = sorted(comp_map.items(), key=lambda x: x[1], reverse=True)
best_name, best_val = sorted_comp[0]
worst_name, worst_val = sorted_comp[-1]
reasons = []
if best_val >= 60:
reasons.append(f"🟢 Pendorong Utama: {best_name} kuat di angka {best_val:.1f}%.")
else:
reasons.append(f"🟡 Sinyal Terkuat: {best_name} masih moderat di {best_val:.1f}%.")
if worst_val < 50:
reasons.append(f"🔴 Penahan Skor: {worst_name} lemah di angka {worst_val:.1f}%.")
if "OFF" in str(macro_status).upper():
reasons.append("🔴 Faktor Makro: Pasar global/IHSG Risk OFF — sebaiknya selektif.")
elif "ON" in str(macro_status).upper():
reasons.append("🟢 Faktor Makro: Pasar global/IHSG mendukung (Risk ON).")
if fund_adj > 0:
reasons.append(f"🟢 Fundamental: Memberi bonus {fund_adj:+.1f}% (valuasi/growth menarik).")
elif fund_adj < 0:
reasons.append(f"🔴 Fundamental: Memberi penalti {fund_adj:+.1f}% (valuasi/rugi).")
if regime_adj > 0:
reasons.append(f"🟢 Rezim ADX: Trending kuat menambah {regime_adj:+.1f}%.")
elif regime_adj < 0:
reasons.append(f"🔴 Rezim ADX: Sideways mengurangi {regime_adj:+.1f}%.")
if trap_adj < 0:
reasons.append(
f"🚨 Bull Trap Terdeteksi: Upper wick panjang di area breakout — penalti {trap_adj:+.1f}% (hindari beli di pucuk)."
)
return reasons
def get_dynamic_risk_pct(final_score: float, macro_status: str,
max_risk: float = 2.0) -> Tuple[float, str]:
is_risk_on = "ON" in str(macro_status).upper()
if final_score >= 80 and is_risk_on:
return max_risk, f"Porsi Penuh ({max_risk:.1f}% risiko modal — keyakinan tinggi & Risk ON)"
elif final_score >= 70:
risk = round(max_risk * 0.75, 2)
return risk, f"Porsi Menengah ({risk:.1f}% risiko modal — sinyal cukup kuat)"
elif final_score >= 60:
risk = round(max_risk * 0.5, 2)
return risk, f"Porsi Hati-hati / Cicil ({risk:.1f}% risiko modal — keyakinan moderat)"
else:
risk = round(max_risk * 0.25, 2)
return risk, f"Mode Defensif ({risk:.1f}% risiko modal — disarankan Wait & See)"

========== LOAD DATA ==========

def _period_for_timeframe(timeframe: str) -> str:
if timeframe == "1mo":
return "10y"
if timeframe == "1wk":
return "5y"
return DATA_PERIOD
@st.cache_data(ttl=CACHE_TTL, max_entries=15, show_spinner=False)
def load_daily_base(ticker: str, fetch_period: str) -> pd.DataFrame:
try:
df = yf.download(ticker, period=fetch_period, interval="1d",
progress=False, auto_adjust=False)
if df is None or df.empty or len(df) < 2:
return pd.DataFrame()
if isinstance(df.columns, pd.MultiIndex):
df.columns = df.columns.get_level_values(0)
if 'Volume' not in df.columns:
df['Volume'] = 0
df.index = pd.to_datetime(df.index)
df = df.dropna(how='all')
if 'Volume' in df.columns:
df['Volume'] = df['Volume'].fillna(0)
return df
except Exception:
return pd.DataFrame()
def _resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
if df is None or df.empty:
return pd.DataFrame()
out = df.copy()
if 'Volume' not in out.columns:
out['Volume'] = 0
agg_rules = {
col: fn for col, fn in [
('Open', 'first'), ('High', 'max'), ('Low', 'min'),
('Close', 'last'), ('Volume', 'sum')
] if col in out.columns
}
if timeframe == "1wk":
out = out.resample('W-FRI').agg(agg_rules).dropna()
elif timeframe == "1mo":
try:
out = out.resample('ME').agg(agg_rules).dropna()
except ValueError:
out = out.resample('M').agg(agg_rules).dropna()
if 'Volume' not in out.columns:
out['Volume'] = 0
return out
@st.cache_data(ttl=CACHE_TTL, max_entries=20, show_spinner=False)
def load_data(ticker: str, timeframe: str) -> pd.DataFrame:
fetch_period = _period_for_timeframe(timeframe)
base_period = "2y" if (IS_CLOUD and timeframe == "1d") else fetch_period
base_df = load_daily_base(ticker, base_period)
if base_df.empty:
return pd.DataFrame()
df = _resample_ohlcv(base_df, timeframe)
if IS_CLOUD and timeframe == "1d" and len(df) > 0:
cutoff_dt = df.index[-1] - pd.Timedelta(days=185)
sliced = df[df.index >= cutoff_dt]
if len(sliced) >= 2:
df = sliced
if len(df) > MAX_CHART_POINTS * 2:
df = df.tail(MAX_CHART_POINTS * 2)
df = df.dropna(how='all')
if 'Volume' in df.columns:
df['Volume'] = df['Volume'].fillna(0)
return df
@st.cache_data(ttl=1800, max_entries=15, show_spinner=False)
def load_backtest_data(ticker: str, timeframe: str = "1d") -> pd.DataFrame:
try:
bt_period = "5y" if timeframe != "1mo" else "10y"
df = yf.download(ticker, period=bt_period, interval="1d",
progress=False, auto_adjust=True)
if df is None or df.empty or len(df) < 50:
return pd.DataFrame()
if isinstance(df.columns, pd.MultiIndex):
df.columns = df.columns.get_level_values(0)
if 'Volume' not in df.columns:
df['Volume'] = 0
df.index = pd.to_datetime(df.index)
df = df.dropna(how='all')
df = _resample_ohlcv(df, timeframe)
return df if len(df) >= 50 else pd.DataFrame()
except Exception:
return pd.DataFrame()

========== SCANNER ==========

@st.cache_data(ttl=SCANNER_CACHE_TTL, max_entries=5, show_spinner=False)
def scan_market_fast(tickers: List[str]) -> pd.DataFrame:
clean_tickers = list(dict.fromkeys([t for t in tickers if t]))
if not clean_tickers:
return pd.DataFrame()
try:
all_data = yf.download(clean_tickers, period="3mo", interval="1d", group_by="ticker",
progress=False, threads=True)
if all_data is None or all_data.empty:
return pd.DataFrame()
is_multi = isinstance(all_data.columns, pd.MultiIndex)
rows = []
for ticker in clean_tickers:
try:
if is_multi:
if ticker not in all_data.columns.get_level_values(0):
continue
df = all_data[ticker].copy()
else:
df = all_data.copy()
if 'Close' not in df.columns:
continue
close_raw = df['Close']
if isinstance(close_raw, pd.DataFrame):
close_raw = close_raw.iloc[:, 0]
close = pd.to_numeric(close_raw, errors='coerce').dropna()
if len(close) < 20:
continue
vol_series = df['Volume'] if 'Volume' in df.columns else pd.Series(0, index=df.index)
if isinstance(vol_series, pd.DataFrame):
vol_series = vol_series.iloc[:, 0]
vol_series = pd.to_numeric(vol_series, errors='coerce').fillna(0)
rsi_series = ta.momentum.rsi(close, window=14) if len(close) >= 14 else pd.Series(50.0, index=close.index)
rsi = float(safe_last(rsi_series, 50.0))
sma20_series = close.rolling(20).mean()
sma20 = float(safe_last(sma20_series, float(close.iloc[-1])))
sma20_prev = float(sma20_series.iloc[-5]) if len(sma20_series) >= 5 and pd.notna(sma20_series.iloc[-5]) else sma20
last_c = float(close.iloc[-1])
prev_c = float(close.iloc[-2]) if len(close) >= 2 else last_c
chg_pct = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
vol_ma = float(vol_series.rolling(20, min_periods=1).mean().iloc[-1]) if len(vol_series) > 0 else 0.0
vol_last = float(vol_series.iloc[-1]) if len(vol_series) > 0 else 0.0
score_val = (
(1 if last_c > sma20 else 0)
+ (1 if sma20 > sma20_prev else 0)
+ (1 if (rsi < 35 or (45 <= rsi <= 68)) else 0)
+ (1 if (vol_ma > 0 and vol_last > vol_ma * 1.2) else 0)
)
rows.append([ticker, round(last_c, 2), round(chg_pct, 2), round(rsi, 2), score_val])
except Exception:
continue
return pd.DataFrame(rows, columns=["Ticker", "Harga", "Chg (%)", "RSI", "Score"])
except Exception:
return pd.DataFrame()

========== INDIKATOR ==========

def add_indicators(df: pd.DataFrame, timeframe: str = "1d") -> pd.DataFrame:
if df is None or df.empty:
return df
df = df.copy()
close = df['Close']
if 'Volume' in df.columns and has_volume(df['Volume']):
volume = df['Volume']
else:
volume = pd.Series(0, index=df.index)
df['Volume'] = 0
df['SMA20'] = safe_sma(close, 20)
df['SMA50'] = safe_sma(close, 50)
if len(df) >= 14:
df['RSI'] = ta.momentum.rsi(close, window=14)
else:
df['RSI'] = 50.0
if len(df) >= 26:
macd = ta.trend.MACD(close)
df['MACD'] = macd.macd()
df['MACD_signal'] = macd.macd_signal()
else:
df['MACD'] = np.nan
df['MACD_signal'] = np.nan
if has_volume(volume):
df['Volume_MA'] = volume.rolling(20, min_periods=1).mean()
else:
df['Volume_MA'] = 0.0
lookback = get_lookback_window(timeframe)
df['support'] = df['Low'].rolling(lookback, min_periods=1).quantile(0.05)
df['resistance'] = df['High'].rolling(lookback, min_periods=1).quantile(0.95)
close_min = close.rolling(lookback, min_periods=1).min()
close_max = close.rolling(lookback, min_periods=1).max()
df['support'] = np.maximum(df['support'], close_min * 0.75)
df['resistance'] = np.minimum(df['resistance'], close_max * 1.30)
df['support'] = df['support'].fillna(close)
df['resistance'] = df['resistance'].fillna(close)
try:
if has_volume(volume):
df['AD'] = ta.volume.acc_dist_index(df['High'], df['Low'], df['Close'],
df['Volume'], fillna=True)
else:
df['AD'] = 0.0
except Exception:
df['AD'] = 0.0
try:
if has_volume(volume):
df['CMF'] = ta.volume.chaikin_money_flow(df['High'], df['Low'],
df['Close'], df['Volume'],
window=20, fillna=True)
else:
df['CMF'] = 0.0
except Exception:
df['CMF'] = 0.0
# ===== ROLLING VWAP (20 bar) =====
try:
if has_volume(volume):
typical_price = (df['High'] + df['Low'] + df['Close']) / 3.0
tp_vol = typical_price * volume
rolling_tp_vol = tp_vol.rolling(20, min_periods=1).sum()
rolling_vol = volume.rolling(20, min_periods=1).sum()
df['VWAP'] = (rolling_tp_vol / rolling_vol.replace(0, np.nan)).ffill()
df['VWAP'] = df['VWAP'].fillna(df['Close'].rolling(20, min_periods=1).mean())
else:
df['VWAP'] = df['Close'].rolling(20, min_periods=1).mean()
except Exception:
df['VWAP'] = df['Close'].rolling(20, min_periods=1).mean()
if len(df) >= 20:
bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
df['BB_upper'] = bb.bollinger_hband()
df['BB_middle'] = bb.bollinger_mavg()
df['BB_lower'] = bb.bollinger_lband()
else:
df['BB_upper'] = np.nan
df['BB_middle'] = np.nan
df['BB_lower'] = np.nan
try:
if len(df) >= 14 and 'High' in df.columns and 'Low' in df.columns:
high_clean = df['High'].ffill().bfill()
low_clean = df['Low'].ffill().bfill()
close_clean = df['Close'].ffill().bfill()
df['ATR'] = ta.volatility.average_true_range(
high_clean, low_clean, close_clean, window=14
)
else:
df['ATR'] = np.nan
except Exception:
df['ATR'] = np.nan
indicator_cols = [
'SMA20', 'SMA50', 'RSI', 'MACD', 'MACD_signal',
'Volume_MA', 'AD', 'CMF', 'BB_upper', 'BB_middle', 'BB_lower',
'support', 'resistance', 'ATR', 'VWAP'
]
for col in indicator_cols:
if col in df.columns:
df[col] = df[col].ffill()
if 'RSI' in df.columns:
df['RSI'] = df['RSI'].fillna(50)
for col in ['MACD', 'MACD_signal', 'AD', 'CMF', 'Volume_MA',
'BB_upper', 'BB_middle', 'BB_lower', 'VWAP']:
if col in df.columns:
df[col] = df[col].fillna(0)
return df

========== RULE-BASED RAW SCORE ==========

def calculate_rule_score_raw(df: pd.DataFrame, volume: pd.Series) -> float:
if df.empty:
return 0.0
rsi = safe_last(df['RSI'], 50)
close = safe_last(df['Close'])
sma20 = safe_last(df['SMA20'], close)
sma50 = safe_last(df['SMA50'], close)
macd = safe_last(df['MACD'], 0)
macd_signal = safe_last(df['MACD_signal'], 0)
vol = safe_last(volume, 0)
vol_ma = safe_last(df['Volume_MA'], 0)
if rsi < 30 and close < sma20:
return 0.0
trend_conditions = [
close > sma20,
sma20 > sma50,
(macd > macd_signal) if not (np.isnan(macd) or np.isnan(macd_signal)) else False,
]
trend_score = sum(trend_conditions) / len(trend_conditions)
meanrev_bonus = 1.0 if rsi < 40 else 0.0
vol_bonus = 1.0 if (has_volume(volume) and vol_ma > 0 and vol > vol_ma) else 0.0
return 0.65 * trend_score + 0.20 * meanrev_bonus + 0.15 * vol_bonus
def calculate_ai_score(df: pd.DataFrame, volume: pd.Series) -> int:
raw = calculate_rule_score_raw(df, volume)
return int(round(raw * 5))

========== MOMENTUM REWARD ==========

def momentum_reward_score(df: pd.DataFrame, lookback: int = 20) -> float:
if df.empty or len(df) < lookback:
return 0.5
returns = df['Close'].pct_change().dropna()
if len(returns) < lookback:
return 0.5
recent_returns = returns.iloc[-lookback:]
freq = (recent_returns > 0).sum() / len(recent_returns)
std = recent_returns.std()
magnitude = (recent_returns.mean() / std) if std > 0 else 0.0
magnitude_norm = float(1.0 / (1.0 + np.exp(-magnitude)))
return float(0.5 * freq + 0.5 * magnitude_norm)

========== ML: FEATURE ENGINEERING ==========

def extract_standardized_features(df: pd.DataFrame, volume: pd.Series) -> pd.DataFrame:
if df is None or df.empty:
return pd.DataFrame()
features = pd.DataFrame(index=df.index)
close = df['Close'].replace(0, np.nan)
sma20 = df['SMA20'].replace(0, np.nan) if 'SMA20' in df.columns else pd.Series(np.nan, index=df.index)
sma50 = df['SMA50'].replace(0, np.nan) if 'SMA50' in df.columns else pd.Series(np.nan, index=df.index)
vol_ma = df['Volume_MA'].replace(0, np.nan) if 'Volume_MA' in df.columns else pd.Series(np.nan, index=df.index)
features['RSI'] = df['RSI'] if 'RSI' in df.columns else 50.0
macd = df['MACD'] if 'MACD' in df.columns else 0.0
macd_sig = df['MACD_signal'] if 'MACD_signal' in df.columns else 0.0
features['MACD_diff'] = (macd - macd_sig) / close
features['dist_SMA20'] = (close / sma20) - 1.0
features['dist_SMA50'] = (close / sma50) - 1.0
features['sma_cross'] = (sma20 / sma50) - 1.0
features['vol_ratio'] = (volume / vol_ma).fillna(1.0)
features['return_5d'] = close.pct_change(5)
features['volatility'] = close.pct_change().rolling(10).std()
return features.replace([np.inf, -np.inf], 0).fillna(0)
def build_ml_features(df: pd.DataFrame, volume: pd.Series) -> pd.DataFrame:
return extract_standardized_features(df, volume)
def create_labels(df: pd.DataFrame, forward_days: int = 5) -> pd.Series:
future_return = df['Close'].shift(-forward_days) / df['Close'] - 1
label = (future_return > 0).astype(int)
label[future_return.isna()] = -1
return label
def train_ml_model(features: pd.DataFrame, labels: pd.Series):
if not SKLEARN_AVAILABLE or len(features) < 50:
return None
try:
if labels.nunique() < 2:
return None
n_est = 40 if IS_CLOUD else 80
model = RandomForestClassifier(
n_estimators=n_est, max_depth=5, min_samples_leaf=5, random_state=42
)
model.fit(features, labels)
return model
except Exception:
return None
def train_ml_model_with_validation(features: pd.DataFrame, labels: pd.Series,
forward_days: int = 5) -> Tuple[Any, Optional[float], int]:
if not SKLEARN_AVAILABLE or len(features) < 50 or labels.nunique() < 2:
return None, None, len(features)
val_acc = None
try:
if len(features) >= 80:
split_idx = int(len(features) * 0.8)
train_end = max(30, split_idx - forward_days)
X_tr, y_tr = features.iloc[:train_end], labels.iloc[:train_end]
X_val, y_val = features.iloc[split_idx:], labels.iloc[split_idx:]
if len(X_val) >= 10 and y_tr.nunique() >= 2:
val_model = RandomForestClassifier(
n_estimators=30 if IS_CLOUD else 50,
max_depth=5, min_samples_leaf=5, random_state=42
)
val_model.fit(X_tr, y_tr)
preds = val_model.predict(X_val)
val_acc = float((preds == y_val).mean() * 100.0)
final_model = train_ml_model(features, labels)
return final_model, val_acc, len(features)
except Exception:
return None, None, len(features)
@st.cache_data(ttl=CACHE_TTL, max_entries=20, show_spinner=False)
def _cached_ml_predict(cache_sig: str, _features: pd.DataFrame, _labels: pd.Series,
forward_days: int) -> Dict[str, Any]:
default_out = {"prob": 0.5, "val_acc": None, "n_samples": 0, "status": "insufficient"}
valid = _labels >= 0
warmup = 50 if len(_features) >= 110 else (20 if len(_features) >= 80 else 0)
if warmup > 0:
mask_warmup = pd.Series(True, index=_features.index)
mask_warmup.iloc[:warmup] = False
valid = valid & mask_warmup
X = _features[valid]
y = _labels[valid]
if len(X) < 30:
return default_out
model, val_acc, n_samples = train_ml_model_with_validation(X, y, forward_days=forward_days)
if model is None:
return default_out
latest = _features.iloc[-1:].fillna(0)
try:
prob = float(model.predict_proba(latest)[0][1])
except Exception:
return default_out
return {"prob": prob, "val_acc": val_acc, "n_samples": n_samples, "status": "ok"}
def get_ml_prediction_details(df: pd.DataFrame, volume: pd.Series, ticker: str,
timeframe: str = "1d") -> Dict[str, Any]:
default_out = {"prob": 0.5, "val_acc": None, "n_samples": 0, "status": "insufficient"}
if not SKLEARN_AVAILABLE or df.empty or len(df) < 60:
return default_out
forward_days = get_forward_days(timeframe)
features = build_ml_features(df, volume)
feat_sig = float(features.iloc[-1].sum()) if not features.empty else 0.0
sig = f"{ticker}:{timeframe}:{len(df)}:{safe_last(df['Close'], 0):.4f}:{feat_sig:.4f}"
cache_key = f"ml_pred{ticker}_{timeframe}"
cached = st.session_state.get(cache_key)
if cached and cached.get('sig') == sig and isinstance(cached.get('details'), dict):
return cached['details']
labels = create_labels(df, forward_days)
details = _cached_ml_predict(sig, features, labels, forward_days)
st.session_state[cache_key] = {'sig': sig, 'prob': details['prob'], 'details': details}
return details
def ml_prediction_score(df: pd.DataFrame, volume: pd.Series, ticker: str,
timeframe: str = "1d") -> float:
return get_ml_prediction_details(df, volume, ticker, timeframe=timeframe)["prob"]
def get_global_ml_probability(ticker_df: pd.DataFrame, volume: pd.Series,
global_model, feature_names) -> float:
if global_model is None or not feature_names:
return 0.5
features = extract_standardized_features(ticker_df, volume)
if features.empty or not all(c in features.columns for c in feature_names):
return 0.5
latest = features[feature_names].iloc[-1:].fillna(0)
try:
return float(global_model.predict_proba(latest)[0][1])
except Exception:
return 0.5

========== SMART MONEY ==========

def calculate_smart_money(df: pd.DataFrame) -> Tuple[int, str]:
if df is None or df.empty or len(df) < 20:
return 0, "Data Tidak Cukup"
if 'Volume' not in df.columns or not has_volume(df['Volume']):
return 0, "Data Tidak Cukup"
score = 0
if safe_last(df['CMF']) > 0:
score += 1
if len(df) >= 5 and safe_last(df['AD']) > df['AD'].iloc[-5]:
score += 1
if has_volume(df['Volume']) and safe_last(df['Volume']) > safe_last(df['Volume_MA']) * 1.5:
score += 1
if safe_last(df['Close']) > safe_last(df['SMA20']):
score += 1
vwap_val = safe_last(df['VWAP'], 0.0) if 'VWAP' in df.columns else 0.0
if vwap_val > 0 and safe_last(df['Close']) > vwap_val:
score += 1
if score >= 4:
status = "Accumulation"
elif score >= 2:
status = "Neutral"
else:
status = "Distribution"
return score, status
def calculate_smart_money_score_normalized(df: pd.DataFrame) -> float:
score, status = calculate_smart_money(df)
if status == "Data Tidak Cukup":
return 0.5
return min(score / 5.0, 1.0)

========== MACRO SCORE ==========

def get_macro_score_normalized():
macro_status, _ = get_macro_signal()
if macro_status == "Risk ON":
return 1.0
elif macro_status == "Neutral":
return 0.5
else:
return 0.0
@st.cache_data(ttl=CACHE_TTL, max_entries=10, show_spinner=False)
def get_macro_data_async():
empty = pd.Series(dtype=float)
tickers = ["^JKSE", "USDIDR=X", "^IXIC"]
try:
raw = yf.download(tickers, period="5d", progress=False,
auto_adjust=False, group_by="ticker", threads=False)
except Exception:
return empty, empty, empty
if raw is None or raw.empty:
return empty, empty, empty
def _extract(ticker):
try:
if isinstance(raw.columns, pd.MultiIndex):
if ticker not in raw.columns.get_level_values(0):
return empty
sub = raw[ticker]
else:
sub = raw
if 'Close' not in sub.columns:
return empty
s = sub['Close']
if isinstance(s, pd.DataFrame):
s = s.iloc[:, 0]
return s.dropna()
except Exception:
return empty
return _extract("^JKSE"), _extract("USDIDR=X"), _extract("^IXIC")
@st.cache_data(ttl=CACHE_TTL, max_entries=10, show_spinner=False)
def get_macro_signal():
try:
ihsg, usd, nasdaq = get_macro_data_async()
if len(ihsg) == 0 and len(usd) == 0 and len(nasdaq) == 0:
return "Neutral", 1
score = 0
if len(ihsg) > 0 and safe_last(ihsg) > safe_mean(ihsg):
score += 1
if len(usd) > 0 and safe_last(usd) < safe_mean(usd):
score += 1
if len(nasdaq) > 0 and safe_last(nasdaq) > safe_mean(nasdaq):
score += 1
if score >= 2:
return "Risk ON", score
elif score == 1:
return "Neutral", score
else:
return "Risk OFF", score
except Exception:
return "Neutral", 1
@st.cache_data(ttl=3600, max_entries=10, show_spinner=False)
def get_sector_rotation():
compact_sectors = {
"Bank": ["BBRI.JK", "BMRI.JK", "BBCA.JK"],
"Mining": ["ADRO.JK", "ANTM.JK", "MBMA.JK"],
"Telco": ["TLKM.JK", "ISAT.JK"],
"Consumer": ["ICBP.JK", "INDF.JK"],
"Auto": ["ASII.JK"],
"Cement": ["SMGR.JK"],
"Energy": ["UNTR.JK"],
}
all_tickers = sorted({t for t_list in compact_sectors.values() for t in t_list})
try:
raw = yf.download(
all_tickers, period="5d", interval="1d",
group_by="ticker", progress=False, auto_adjust=False, threads=False
)
except Exception:
return "Neutral", {}
if raw is None or raw.empty:
return "Neutral", {}
is_multi = isinstance(raw.columns, pd.MultiIndex)
sector_perf = {}
for sector, tickers in compact_sectors.items():
returns = []
for t in tickers:
try:
if is_multi:
if t not in raw.columns.get_level_values(0):
continue
sub = raw[t]
else:
sub = raw
if 'Close' not in sub.columns:
continue
close = sub['Close']
if isinstance(close, pd.DataFrame):
close = close.iloc[:, 0]
close = close.dropna()
if len(close) < 2:
continue
first = close.iloc[0]
if first == 0 or pd.isna(first):
continue
returns.append(float((safe_last(close) - first) / first))
except Exception:
continue
if returns:
sector_perf[sector] = sum(returns) / len(returns)
if not sector_perf:
return "Neutral", sector_perf
best = max(sector_perf, key=sector_perf.get)
return best, sector_perf
@st.cache_data(ttl=120, show_spinner=False)
def get_portfolio_current_prices(tickers: Tuple[str, ...]) -> Dict[str, Optional[float]]:
tickers_list = list(tickers)
if not tickers_list:
return {}
try:
data = yf.download(tickers_list, period="5d", interval="1d",
progress=False, auto_adjust=False,
group_by="ticker", threads=True)
if data is None or data.empty:
return {t: None for t in tickers}
out = {}
is_multi = isinstance(data.columns, pd.MultiIndex)
for t in tickers:
try:
if is_multi:
if t not in data.columns.get_level_values(0):
out[t] = None
continue
sub = data[t]
else:
sub = data
close = sub['Close']
if isinstance(close, pd.DataFrame):
close = close.iloc[:, 0]
close = close.dropna()
if len(close) == 0:
out[t] = None
else:
val = close.iloc[-1]
out[t] = None if pd.isna(val) else float(val)
except Exception:
out[t] = None
return out
except Exception:
return {t: None for t in tickers}

========== BACKTEST ==========

def backtest_strategy(df, initial_capital=1000000, rsi_buy=35, rsi_sell=70,
sma_period=20, buy_comm=BUY_FEE_IDX, sell_comm=SELL_FEE_IDX,
strategy_mode="mean_reversion", use_next_open=True):
if df is None or df.empty or len(df) < 50:
return None
df = df.dropna(subset=['Close']).copy()
if len(df) < 50:
return None
df['sma'] = df['Close'].rolling(sma_period).mean()
df['rsi'] = ta.momentum.rsi(df['Close'], window=14)
df['sma'] = df['sma'].fillna(df['Close'])
df['rsi'] = df['rsi'].fillna(50)
if strategy_mode == "trend_dip":
df['buy_signal'] = (df['rsi'] < rsi_buy) & (df['Close'] > df['sma'])
df['sell_signal'] = (df['rsi'] > rsi_sell) | (df['Close'] < df['sma'])
else:
df['buy_signal'] = df['rsi'] < rsi_buy
df['sell_signal'] = df['rsi'] > rsi_sell
position = 0
cash = initial_capital
trades = []
equity_curve = [initial_capital]
equity_dates = [df.index[0]]
realized_pnls = []
pending_entry = None
for i in range(1, len(df)):
close_price = float(df['Close'].iloc[i])
sig_idx = i - 1 if use_next_open else i
if use_next_open and 'Open' in df.columns:
raw_open = df['Open'].iloc[i]
exec_price = float(raw_open) if (pd.notna(raw_open) and raw_open > 0) else close_price
else:
exec_price = close_price
if df['buy_signal'].iloc[sig_idx] and position <= 1e-9 and exec_price > 0:
shares_bought = cash / (exec_price * (1 + buy_comm))
pending_entry = (exec_price, shares_bought, cash)
position = shares_bought
cash = 0
trades.append(('BUY', df.index[i], exec_price))
elif df['sell_signal'].iloc[sig_idx] and position > 1e-9 and exec_price > 0:
proceeds = position * exec_price * (1 - sell_comm)
if pending_entry is not None:
realized_pnls.append(proceeds - pending_entry[2])
pending_entry = None
cash = proceeds
position = 0
trades.append(('SELL', df.index[i], exec_price))
pos_value = position * close_price * (1 - sell_comm) if position > 1e-9 else 0
total_value = cash + pos_value
equity_curve.append(total_value)
equity_dates.append(df.index[i])
if position > 1e-9:
final_price = float(df['Close'].iloc[-1])
proceeds = position * final_price * (1 - sell_comm)
if pending_entry is not None:
realized_pnls.append(proceeds - pending_entry[2])
pending_entry = None
cash = proceeds
position = 0
trades.append(('SELL (EOP)', df.index[-1], final_price))
if len(equity_curve) > 0:
equity_curve[-1] = cash
else:
equity_curve.append(cash)
equity_dates.append(df.index[-1])
final_capital = cash
total_return = (final_capital - initial_capital) / initial_capital * 100
first_close = df['Close'].iloc[0]
if pd.notna(first_close) and first_close > 0:
bh_return = (safe_last(df['Close']) / first_close - 1) * 100
else:
bh_return = 0
if equity_curve:
eq = np.array(equity_curve, dtype=float)
running_max = np.maximum.accumulate(eq)
with np.errstate(divide='ignore', invalid='ignore'):
drawdowns = np.where(running_max > 0, (eq - running_max) / running_max, 0.0)
mdd = float(np.nanmin(drawdowns) * 100)
else:
mdd = 0.0
if realized_pnls:
winning = sum(p for p in realized_pnls if p > 0)
losing = abs(sum(p for p in realized_pnls if p < 0))
if losing > 0:
profit_factor = winning / losing
elif winning > 0:
profit_factor = float('inf')
else:
profit_factor = 0.0
win_rate = sum(1 for p in realized_pnls if p > 0) / len(realized_pnls) * 100
else:
profit_factor = 0.0
win_rate = 0.0
return {
'final_capital': final_capital,
'total_return': total_return,
'num_trades': len(trades),
'trades': trades,
'equity_curve': equity_curve,
'equity_dates': equity_dates,
'bh_return': bh_return,
'mdd': mdd,
'profit_factor': profit_factor,
'win_rate': win_rate,
'realized_pnls': realized_pnls,
}
@st.cache_data(ttl=1800, max_entries=15, show_spinner=False)
def get_multi_timeframe_trend(ticker):
mtf_period = "2y" if IS_CLOUD else DATA_PERIOD
base_df = load_daily_base(ticker, mtf_period)
daily = base_df
weekly = _resample_ohlcv(base_df, "1wk")
monthly = _resample_ohlcv(base_df, "1mo")
def trend(df):
if df.empty or len(df) < 20:
return "Neutral"
close = df["Close"]
sma20 = close.rolling(20).mean()
last_c = safe_last(close, np.nan)
last_s = safe_last(sma20, np.nan)
if pd.isna(last_c) or pd.isna(last_s):
return "Neutral"
if last_c > last_s:
return "Bullish"
elif last_c < last_s:
return "Bearish"
return "Neutral"
return {
"Daily": trend(daily),
"Weekly": trend(weekly),
"Monthly": trend(monthly)
}
def get_all_signals(df, volume, ticker):
ai_score = calculate_ai_score(df, volume)
smart_score, smart_status = calculate_smart_money(df)
macro_status, macro_score = get_macro_signal()
best_sector, _ = get_sector_rotation()
confidence = ai_score * 10
if smart_status == "Accumulation":
confidence += 15
elif smart_status == "Distribution":
confidence -= 15
if macro_status == "Risk ON":
confidence += 10
elif macro_status == "Risk OFF":
confidence -= 10
ticker_sector = get_ticker_sector(ticker)
if ticker_sector is not None and best_sector != "Neutral" and ticker_sector == best_sector:
confidence += 5
confidence = max(0, min(80, confidence))
confidence = int(round(confidence * 100 / 80))
return {
'ai_score': ai_score,
'smart_score': smart_score,
'smart_status': smart_status,
'macro_status': macro_status,
'macro_score': macro_score,
'best_sector': best_sector,
'confidence': confidence
}
def weighted_decision_engine(df, volume, ticker, timeframe="1d"):
signals = get_all_signals(df, volume, ticker)
tech_score = signals['ai_score'] / 5
smart_map = {"Accumulation": 1, "Neutral": 0.5, "Distribution": 0, "Data Tidak Cukup": 0.5}
smart_score = smart_map.get(signals['smart_status'], 0.5)
macro_map = {"Risk ON": 1, "Neutral": 0.5, "Risk OFF": 0}
macro_score = macro_map.get(signals['macro_status'], 0.5)
ticker_sector = get_ticker_sector(ticker)
if ticker_sector is None or signals['best_sector'] == "Neutral":
sector_score = 0.5
elif ticker_sector == signals['best_sector']:
sector_score = 1.0
else:
sector_score = 0.0
returns = df['Close'].pct_change().dropna()
pp = {"1d": 252, "1wk": 52, "1mo": 12}.get(timeframe, 252)
vol = returns.std() * np.sqrt(pp) if len(returns) > 1 else 0
if vol < 0.15:
risk_score = 1
elif vol < 0.30:
risk_score = 0.6
else:
risk_score = 0.2
momentum = df['Close'].pct_change(5).iloc[-1] if len(df) >= 5 else 0
if pd.isna(momentum):
momentum = 0
if momentum > 0.05:
momentum_score = 1
elif momentum > 0:
momentum_score = 0.6
else:
momentum_score = 0.2
final_score = (
0.30 * tech_score +
0.20 * smart_score +
0.15 * macro_score +
0.10 * sector_score +
0.10 * risk_score +
0.15 * momentum_score
)
return round(final_score * 100, 2)

========== ENSEMBLE AI SCORE ==========

def ensemble_ai_score(df: pd.DataFrame, volume: pd.Series, ticker: str,
timeframe: str = "1d") -> Tuple[float, Dict]:
rule_score = calculate_rule_score_raw(df, volume)
if st.session_state.global_ml_model is not None:
ml_prob = get_global_ml_probability(
df, volume, st.session_state.global_ml_model,
st.session_state.global_feature_names
)
else:
ml_prob = ml_prediction_score(df, volume, ticker, timeframe=timeframe)
smart_score = calculate_smart_money_score_normalized(df)
macro_score = get_macro_score_normalized()
reward_score = momentum_reward_score(df, lookback=20)
w_rule, w_ml, w_smart, w_macro, w_reward = 0.25, 0.25, 0.20, 0.20, 0.10
final = (w_rule * rule_score + w_ml * ml_prob + w_smart * smart_score +
w_macro * macro_score + w_reward * reward_score) * 100
final = float(np.clip(final, 0, 100))
breakdown = {
"rule": rule_score * 100,
"ml": ml_prob * 100,
"smart": smart_score * 100,
"macro": macro_score * 100,
"reward": reward_score * 100
}
return final, breakdown

========== PORTFOLIO OPTIMIZER HELPERS ==========

@st.cache_data(ttl=1800, max_entries=5, show_spinner=False)
def get_portfolio_returns(tickers_tuple: Tuple[str, ...], period: str = "1y"):
tickers = list(tickers_tuple)
if not tickers:
return pd.DataFrame()
try:
data = yf.download(tickers, period=period, interval="1d",
progress=False, auto_adjust=False)
except Exception:
return pd.DataFrame()
if data is None or data.empty:
return pd.DataFrame()
if 'Close' not in data.columns and not isinstance(data.columns, pd.MultiIndex):
return pd.DataFrame()
try:
close_data = data['Close']
except KeyError:
return pd.DataFrame()
if isinstance(close_data, pd.Series):
close_data = close_data.to_frame()
if close_data.empty:
return pd.DataFrame()
close_data = close_data.dropna(axis=1, how='all')
if close_data.empty or len(close_data.columns) < 2:
return pd.DataFrame()
return close_data.pct_change().dropna()
def _calc_sharpe_components(weights, mean_returns, cov_matrix, risk_free_rate: float = 0.0):
port_return = float(np.sum(mean_returns * weights) * 252)
port_var = float(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))
port_vol = float(np.sqrt(max(0.0, port_var)))
sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else 0.0
return port_return, port_vol, sharpe
def portfolio_statistics(weights, returns, cov_matrix, risk_free_rate: float = 0.0):
return _calc_sharpe_components(weights, returns.mean().values, np.asarray(cov_matrix), risk_free_rate)
def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate: float = 0.0):
_, _, sharpe = _calc_sharpe_components(weights, mean_returns, cov_matrix, risk_free_rate)
return -sharpe
def optimize_portfolio(returns, max_weight: float = 1.0, risk_free_rate: float = 0.0):
n_assets = len(returns.columns)
init_weights = np.array([1/n_assets] * n_assets)
eff_max = max(float(max_weight), 1.0 / n_assets)
bounds = tuple((0, min(1.0, eff_max)) for _ in range(n_assets))
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
mean_returns = returns.mean().values
cov_matrix = returns.cov().values
result = minimize(
negative_sharpe, init_weights, args=(mean_returns, cov_matrix, risk_free_rate),
method='SLSQP', bounds=bounds, constraints=constraints,
options={'maxiter': 1000, 'ftol': 1e-9}
)
return result.x if result.success else init_weights
def compute_bounded_stoploss(ref_price: float, support: float, ticker: str,
atr_display: float) -> Tuple[float, str]:
"""
Menghitung Stop Loss yang patuh batas minimum harga saham BEI (Rp50 untuk
saham reguler > Rp50) dan batas risiko maksimal (15% dari harga acuan),
sehingga ATR ekstrem tidak menghasilkan SL tidak realistis.
"""
if ref_price <= 0:
return 0.0, "Harga tidak valid"
idx_stock = is_idx_stock(ticker)
idx_min = IDX_MIN_PRICE if (idx_stock and ref_price > IDX_MIN_PRICE) else (1.0 if idx_stock else 0.01)
pct_floor = ref_price * (1.0 - MAX_SL_DISTANCE_PCT)
raw_floor = max(idx_min, pct_floor)
min_sl_floor = round_idx_tick(raw_floor, ticker, mode="ceil")
if min_sl_floor >= ref_price:
tick = get_idx_tick_size(ref_price) if idx_stock else 0.01
min_sl_floor = max(idx_min if idx_min < ref_price else 0.0, round_idx_tick(ref_price - tick, ticker, mode="floor"))
stoploss = 0.0
sl_method = ""
cap_label = (
f"Max-Risk Cap ({MAX_SL_DISTANCE_PCT100:.0f}% / min BEI Rp{IDX_MIN_PRICE:.0f})"
if (idx_stock and ref_price > IDX_MIN_PRICE)
else f"Max-Risk Cap ({MAX_SL_DISTANCE_PCT100:.0f}%)"
)
if atr_display > 0:
sl_atr = round_idx_tick(ref_price - ATR_STOP_MULT * atr_display, ticker, mode="floor")
if min_sl_floor <= sl_atr < ref_price:
stoploss = sl_atr
sl_method = f"ATR-based (Entry − {ATR_STOP_MULT:.0f}×ATR)"
else:
sl_sup = round_idx_tick(support * 0.97, ticker, mode="floor") if support > 0 else 0.0
if min_sl_floor <= sl_sup < ref_price:
stoploss = sl_sup
sl_method = "Support-based (SL ATR terlalu lebar >15% / < Rp50)"
else:
stoploss = min_sl_floor
sl_method = cap_label
else:
sl_sup = round_idx_tick(support * 0.97, ticker, mode="floor") if support > 0 else 0.0
if min_sl_floor <= sl_sup < ref_price:
stoploss = sl_sup
sl_method = "Fallback support-based (ATR tidak tersedia)"
else:
stoploss = min_sl_floor
sl_method = cap_label
if stoploss >= ref_price and ref_price > 0:
tick = get_idx_tick_size(ref_price) if idx_stock else 0.01
stoploss = max(0.0, round_idx_tick(ref_price - tick, ticker, mode="floor"))
return float(stoploss), sl_method
def calculate_trade_plan(df: pd.DataFrame, ticker: str, atr_display: float) -> Dict[str, Any]:
price = safe_last(df['Close'])
support = safe_last(df['support'], price * 0.95)
resistance = safe_last(df['resistance'], price * 1.05)
breakdown_note = ""
if support > 0 and price < support:
entry = round_idx_tick(price, ticker, mode="nearest")
breakdown_note = "⚠️ Harga saat ini di bawah support — area beli disesuaikan ke harga pasar; tunggu konfirmasi pantulan."
else:
entry = round_idx_tick((support + price) / 2, ticker, mode="nearest")
stoploss, sl_method = compute_bounded_stoploss(entry, support, ticker, atr_display)
target1 = round_idx_tick(resistance, ticker, mode="floor")
plan_note = breakdown_note
if resistance > 0 and price >= resistance * 0.98:
if entry >= target1:
proj_step = min(entry * MAX_SL_DISTANCE_PCT * 2, ATR_STOP_MULT * atr_display) if atr_display > 0 else (entry * 0.05)
proj_step = max(proj_step, entry * 0.05)
target1 = round_idx_tick(entry + proj_step, ticker, mode="ceil")
plan_note = "⚠️ Harga sudah menembus resistance — TP 1 memakai proyeksi breakout. Waspadai false breakout."
elif not plan_note:
plan_note = "⚠️ Harga sudah dekat resistance (≥98%) — R:R cenderung ketat; pertimbangkan tunggu pullback atau konfirmasi breakout."
elif target1 <= entry:
proj_step = max(entry * 0.05, (entry - stoploss) * 2.0)
target1 = round_idx_tick(entry + proj_step, ticker, mode="ceil")
risk_per_share = entry - stoploss
reward = target1 - entry
rr = reward / risk_per_share if risk_per_share > 0 else 0.0
return {
"price": price, "support": support, "resistance": resistance,
"entry": entry, "stoploss": stoploss, "target1": target1,
"risk_per_share": risk_per_share, "reward": reward, "rr": rr,
"sl_method": sl_method, "note": plan_note,
}

========== QUERY PARAMS COMPAT ==========

def _get_ticker_qp(default):
try:
return st.query_params.get("ticker", default)
except AttributeError:
return st.experimental_get_query_params().get("ticker", [default])[0]
def _set_ticker_qp(value):
try:
if st.query_params.get("ticker") != value:
st.query_params["ticker"] = value
except AttributeError:
if st.experimental_get_query_params().get("ticker", [None])[0] != value:
st.experimental_set_query_params(ticker=value)

========== SIDEBAR ==========

with st.sidebar:
st.markdown("# 📊 Smart Market Dashboard")
if IS_CLOUD:
st.info("☁️ Mode Cloud - Performa optimal. Model ML menggunakan data per ticker.")
url_ticker = _get_ticker_qp(DEFAULT_TICKER)
ticker_input = st.text_input("Ticker", value=url_ticker,
help="Contoh: BBCA, BBRI, MBMA, ASII, atau ^JKSE untuk IHSG.")
ticker = fix_ticker(ticker_input)
if not ticker:
st.caption(f"Ticker kosong — menggunakan default {DEFAULT_TICKER}.")
ticker = DEFAULT_TICKER
else:
_set_ticker_qp(ticker)
if ticker != ticker_input.strip().upper():
st.info(f"Format: {ticker}")
timeframe = st.selectbox("Timeframe", list(TIMEFRAMES.keys()))
if st.session_state._last_ticker != ticker or st.session_state._last_timeframe != timeframe:
ticker_changed = st.session_state._last_ticker != ticker
st.session_state._last_ticker = ticker
st.session_state._last_timeframe = timeframe
st.session_state.last_resistance = None
st.session_state.last_breakout_notify_time = None
st.session_state.last_volume_notify_time = None
if ticker_changed:
st.session_state.pop('risk_pct_input_widget', None)
st.session_state.pop('_ai_risk_pct', None)
st.session_state.pop('_ai_risk_note', None)
st.session_state.pop('sl_atr_input', None)
st.session_state.pop('sl_manual_input', None)
st.markdown("### ⚙️ Pengaturan Alert")
st.slider("Volume spike multiplier", 1.0, 5.0, step=0.1, key="user_volume_spike_threshold")
st.number_input("Breakout cooldown (jam)", 1, 72, key="user_breakout_cooldown_hours")
st.number_input("Volume spike cooldown (jam)", 1, 48, key="user_volume_cooldown_hours",
help="Jeda minimum sebelum notifikasi volume spike muncul lagi untuk ticker yang sama.")
if st.button("🔄 Refresh Data", use_container_width=True):
st.cache_data.clear()
st.session_state.global_ml_model = None
st.session_state.pop('risk_pct_input_widget', None)
st.session_state.pop('_ai_risk_pct', None)
st.session_state.pop('_ai_risk_note', None)
st.session_state.pop('sl_atr_input', None)
st.session_state.pop('sl_manual_input', None)
for k in list(st.session_state.keys()):
if k.startswith("ml_pred"):
del st.session_state[k]
st.rerun()
st.markdown("---")
current_dir = os.path.dirname(os.path.abspath(file)) if 'file' in globals() else os.getcwd()
model_path = os.path.join(current_dir, "global_model.joblib")
if st.session_state.global_ml_model is None:
if os.path.exists(model_path):
try:
saved = joblib.load(model_path)
st.session_state.global_ml_model = saved['model']
st.session_state.global_feature_names = saved['feature_names']
st.success("✅ Global ML model ready")
except Exception as e:
st.error(f"❌ Gagal memuat model: {e}")
else:
st.caption("ℹ️ Model global tidak ditemukan — pakai ML per ticker.")
else:
st.caption("✅ Global ML model loaded")
st.markdown("---")
st.caption("Data dari Yahoo Finance | Update 5 menit")

========== LOAD DATA ==========

with st.spinner("Memuat data..."):
data = load_data(ticker, TIMEFRAMES[timeframe])
if data.empty or len(data) < 5:
st.warning(f"Data tidak cukup untuk {ticker} (minimal 5 periode) atau Yahoo Finance sedang tidak merespons.")
st.stop()
data = add_indicators(data, timeframe)
if len(data) < 50:
st.warning(
f"⚠️ Data historis terbatas ({len(data)} baris < 50). "
f"SMA50, RSI, ADX, dan ML mungkin kurang akurat. "
f"Saham IPO baru atau timeframe 1mo pada emiten dengan histori pendek bisa kena imbas."
)

========== ALERT CHECK ==========

if not data.empty and len(data) > 1:
current_price = safe_last(data['Close'])
prev_resistance = data['resistance'].iloc[-2]
atr_val_alert = safe_last(data['ATR'], 0.0) if 'ATR' in data.columns and pd.notna(data['ATR'].iloc[-1]) else 0.0
if should_notify_breakout(current_price, prev_resistance, atr_val_alert):
excess_pct = (current_price - prev_resistance) / prev_resistance * 100
trap_alert = detect_upper_wick_trap(data)
if trap_alert.get("is_trap"):
show_notification(
f"🚨 BULL TRAP! Breakout +{excess_pct:.2f}% tapi upper wick "
f"{trap_alert['upper_wick_pct']:.0f}% — jangan terjebak!",
"toast", "⚠️"
)
else:
show_notification(
f"🚀 CONFIRMED BREAKOUT! +{excess_pct:.2f}% di atas resistance "
f"{prev_resistance:.2f} (filter ATR aktif)",
"toast", "🚀"
)
st.session_state.last_resistance = prev_resistance
st.session_state.last_breakout_notify_time = datetime.now()
volume = data['Volume'] if 'Volume' in data.columns else pd.Series(0, index=data.index)
if has_volume(volume):
vol_last = safe_last(volume)
vol_ma = safe_last(data['Volume_MA'])
if vol_ma > 0:
volume_ratio = vol_last / vol_ma
if should_notify_volume_spike(volume_ratio):
show_notification(f"🔥 Volume Spike! {volume_ratio:.1f}x", "toast", "⚠️")
st.session_state.last_volume_notify_time = datetime.now()
else:
volume = data['Volume'] if 'Volume' in data.columns else pd.Series(0, index=data.index)

========== HEADER HARGA ==========

st.title(f"📈 {ticker}")
last_close = safe_last(data['Close'])
last_high = safe_last(data['High'])
last_low = safe_last(data['Low'])
prev_close = data['Close'].iloc[-2] if len(data) > 1 else last_close
change = last_close - prev_close
change_pct = (change / prev_close) * 100 if prev_close != 0 else 0
if 'ATR' in data.columns and len(data) > 0 and pd.notna(data['ATR'].iloc[-1]) and data['ATR'].iloc[-1] > 0:
atr_display = float(data['ATR'].iloc[-1])
atr_display_str = f"{atr_display:.2f}"
else:
atr_display = 0.0
atr_display_str = "N/A"
atr_help_text = "Average True Range — ukuran volatilitas. Dipakai untuk filter breakout & stop loss."
if atr_display_str == "N/A":
if len(data) < 14:
atr_help_text += f" ⚠️ Belum tersedia ({len(data)} bar < 14 minimum untuk ATR)."
else:
atr_help_text += " ⚠️ ATR belum terbentuk (pergerakan harga datar/kurang bar aktif)."
col1, col2, col3, col4 = st.columns(4)
col1.metric("Harga Terakhir", format_price(last_close, ticker, with_currency=False), f"{change_pct:.2f}%", delta_color="normal")
col2.metric("Hari Ini - Tertinggi", format_price(last_high, ticker, with_currency=False))
col3.metric("Hari Ini - Terendah", format_price(last_low, ticker, with_currency=False))
col4.metric("ATR (14)", atr_display_str, help=atr_help_text)
fund_summary = get_fundamental_summary(ticker)
if fund_summary:
def _fmt_metric(val, suffix="x", is_pct=False):
if val is None or (isinstance(val, float) and pd.isna(val)):
return "N/A"
return f"{val:.2f}{suffix}" if not is_pct else f"{val:.2f}%"
per_txt = _fmt_metric(fund_summary.get("PER"), "x")
pbv_txt = _fmt_metric(fund_summary.get("PBV"), "x")
mcap_val = fund_summary.get("MarketCap")
mcap_t = f"Rp {mcap_val/1e12:.2f} T" if (mcap_val is not None and not pd.isna(mcap_val)) else "N/A"
div_txt = _fmt_metric(fund_summary.get("DivYield"), "%", is_pct=True)
fx_tag = ""
if fund_summary.get("FXAdjusted"):
fx_tag = f" (disesuaikan kurs {fund_summary.get('FinancialCurrency')}/{fund_summary.get('TradeCurrency')})"
st.caption(f"🏢 Fundamental: PER: {per_txt} | PBV: {pbv_txt} | Market Cap: {mcap_t} | Div. Yield: {div_txt}{fx_tag}")
else:
st.caption("🏢 Fundamental: N/A (indeks atau data Yahoo tidak tersedia)")
ad_val = safe_last(data['AD'])
cmf_val = safe_last(data['CMF'])
vwap_val_hdr = safe_last(data['VWAP'], 0.0) if 'VWAP' in data.columns else 0.0
if not has_volume(volume):
ad_status = "N/A (Tanpa Volume)"
cmf_status = "N/A"
else:
if len(data) >= 5:
ad_prev = data['AD'].iloc[-5]
ad_status = "Akumulasi (Tren Naik)" if ad_val > ad_prev else "Distribusi (Tren Turun)" if ad_val < ad_prev else "Netral"
else:
ad_status = "Netral"
cmf_status = "Akumulasi" if cmf_val > 0.05 else "Distribusi" if cmf_val < -0.05 else "Netral"
ad_val_str = format_compact_number(ad_val) if has_volume(volume) else "N/A"
cmf_val_str = f"{cmf_val:.3f}" if has_volume(volume) else "N/A"
vwap_hdr_str = f"{vwap_val_hdr:.2f}" if (vwap_val_hdr > 0 and has_volume(volume)) else "N/A"
st.markdown(f"""

📊 A/D (Slope 5 bar): {ad_status} ({ad_val_str})   |  
💰 Chaikin Money Flow (CMF20): {cmf_status} ({cmf_val_str})   |  
📏 ATR(14): {atr_display_str}   |  
💜 VWAP(20): {vwap_hdr_str}

""", unsafe_allow_html=True)
st.markdown("---")

========== HITUNG SEKALI UNTUK TAB 0 & TAB 2 ==========

ml_details_main = (
{"prob": get_global_ml_probability(data, volume, st.session_state.global_ml_model, st.session_state.global_feature_names),
"val_acc": None, "n_samples": 0, "status": "global"}
if st.session_state.global_ml_model is not None
else get_ml_prediction_details(data, volume, ticker, timeframe=timeframe)
)
raw_ens_main, brk_main = ensemble_ai_score(data, volume, ticker, timeframe)
sig_main = get_all_signals(data, volume, ticker)
fund_adj_main, fund_msg_main = evaluate_fundamental_adjustment(fund_summary)
reg_main = detect_market_regime(data)
regime_adj_main = reg_main["adj"]
trap_info_main = detect_upper_wick_trap(data)
trap_adj_main = -5.0 if trap_info_main.get("is_trap") else 0.0
total_adj_main = fund_adj_main + regime_adj_main + trap_adj_main
score_main = float(np.clip(raw_ens_main + total_adj_main, 0, 100))
dyn_risk_main, sizing_note_main = get_dynamic_risk_pct(score_main, sig_main['macro_status'], MAX_RISK_PCT_WARNING)
corp_event_msg = check_upcoming_corporate_event(ticker)
xai_reasons_main = generate_xai_explanation(
brk_main, sig_main['macro_status'],
fund_adj=fund_adj_main, regime_adj=regime_adj_main, trap_adj=trap_adj_main
)
mtf_main = get_multi_timeframe_trend(ticker)
news_items_main = get_indo_stock_news(ticker) if not is_index_ticker(ticker) else []
st.session_state['_ai_risk_pct'] = float(dyn_risk_main)
st.session_state['_ai_risk_note'] = sizing_note_main

========== TABS ==========

tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
"🎯 Keputusan", "📈 Grafik", "🤖 AI Signal", "🔍 Scanner", "📁 Portfolio",
"🧪 Backtest", "📖 Info", "🏦 Smart Money", "🌍 Macro Market", "🔄 Sector Flow"
])

========== TAB 0: KEPUTUSAN FINAL ==========

with tab0:
st.header(f"🎯 Ringkasan Keputusan Final — {ticker}")
if is_idx_stock(ticker) and has_volume(volume):
tf_day_divisor = {"1d": 1, "1wk": 5, "1mo": 21}.get(timeframe, 1)
avg_daily_val = safe_last(data['Close']) * (safe_last(data['Volume_MA']) / tf_day_divisor)
if avg_daily_val > 0 and avg_daily_val < 1_000_000_000:
st.warning(
f"⚠️ Saham kurang likuid (estimasi rata-rata nilai transaksi harian "
f"Rp {format_compact_number(avg_daily_val)} < Rp 1 Miliar). "
f"Waspadai risiko susah jual dan harga mudah dimanipulasi."
)
if corp_event_msg:
st.warning(corp_event_msg)
if trap_info_main.get("is_trap"):
st.error(
f"🚨 BULL TRAP TERDETEKSI: Upper wick {trap_info_main['upper_wick_pct']:.0f}% "
f"dari range candle" +
(f" + volume spike {trap_info_main['volume_ratio']:.1f}x" if trap_info_main.get('volume_ratio', 0) >= 1.5 else "") +
(" di dekat resistance" if trap_info_main.get('near_resistance') else "") +
" → skor dikurangi -5%. Hindari membeli di pucuk pantulan; tunggu konfirmasi close kuat di atas resistance."
)
c_v1, c_v2, c_v3 = st.columns([1.2, 1.2, 1.6])
with c_v1:
st.metric("Skor Akhir AI", f"{score_main:.1f}%", delta=f"{total_adj_main:+.1f}% Fund/ADX/Trap")
with c_v2:
st.metric("Kondisi Pasar & Sektor", f"{sig_main['macro_status']}", delta=f"Lead: {sig_main['best_sector']}")
with c_v3:
if score_main >= 75:
st.success("🚀 KEPUTUSAN: STRONG BUY — Sinyal kuat, layak eksekusi sesuai rencana.")
elif score_main >= 60:
st.info("🟡 KEPUTUSAN: BUY / CICIL — Cukup positif, masuk bertahap.")
elif score_main >= 45:
st.warning("⚠️ KEPUTUSAN: WAIT & SEE — Arah belum jelas, tahan pembelian.")
else:
st.error("🔻 KEPUTUSAN: AVOID / SELL — Tren lemah atau berisiko tinggi.")
st.caption(f"{fund_msg_main} | {reg_main['desc']}")
plan_0 = calculate_trade_plan(data, ticker, atr_display)
entry_0 = plan_0["entry"]
sl_0 = plan_0["stoploss"]
tp_0 = plan_0["target1"]
risk_per_share_0 = plan_0["risk_per_share"]
rr_0 = plan_0["rr"]
plan_title = "📋 Rencana Harga Order (Fraksi BEI)" if is_idx_stock(ticker) else "📋 Level Teknikal Referensi"
st.subheader(plan_title)
unit_suffix = "/lbr" if is_idx_stock(ticker) else " pts"
delta_fmt = f"-{risk_per_share_0:,.0f}{unit_suffix}" if is_idx_stock(ticker) else f"-{risk_per_share_0:,.2f}{unit_suffix}"
tp_delta_fmt = f"+{max(0.0, tp_0 - entry_0):,.0f}{unit_suffix}" if is_idx_stock(ticker) else f"+{max(0.0, tp_0 - entry_0):,.2f}{unit_suffix}"
cp1, cp2, cp3, cp4 = st.columns(4)
cp1.metric("🎯 Area Beli (Entry)", format_price(entry_0, ticker))
cp2.metric("🛑 Batas Rugi (Stop Loss)", format_price(sl_0, ticker), delta=delta_fmt, delta_color="inverse", help=plan_0["sl_method"])
cp3.metric("💰 Target Jual (TP 1)", format_price(tp_0, ticker), delta=tp_delta_fmt)
cp4.metric("⚖️ Risk : Reward", f"1 : {rr_0:.2f}", delta="Ideal (>1:2)" if rr_0 >= 2 else "Ketat (<1:2)")
st.caption(f"Metode Stop Loss: {plan_0['sl_method']}")
if plan_0.get("note"):
st.caption(plan_0["note"])
if is_index_ticker(ticker):
st.info("ℹ️ Ticker ini adalah indeks pasar (tidak bisa dibeli langsung dalam Lot). Masukkan kode saham BEI seperti BBCA, BBRI, MBMA, atau TLKM untuk menghitung Lot & mencatat ke Portfolio.")
else:
st.subheader("🧮 Hitung Jumlah Lot Aman (Otomatis)")
ck1, ck2 = st.columns([1, 2])
with ck1:
modal_label = "Masukkan Modal Anda (Rp)" if is_idx_stock(ticker) else "Masukkan Modal Anda"
modal_quick = st.number_input(modal_label, min_value=100_000.0, value=10_000_000.0, step=1_000_000.0, key="quick_modal_tab0")
with ck2:
st.info(f"🤖 Alokasi Risiko AI: {sizing_note_main}")
if risk_per_share_0 > 0 and entry_0 > 0:
fee_mult = (1.0 + BUY_FEE_IDX) if is_idx_stock(ticker) else 1.0
max_loss_rp = modal_quick * (dyn_risk_main / 100.0)
rec_shares = int(max_loss_rp / risk_per_share_0)
rec_lots = rec_shares // 100
total_buy_rp = rec_lots * 100 * entry_0 * fee_mult
if total_buy_rp > modal_quick:
rec_lots = int(modal_quick // (entry_0 * 100 * fee_mult))
total_buy_rp = rec_lots * 100 * entry_0 * fee_mult
st.success(
f"✅ Maksimal Beli Aman: {rec_lots:,} Lot ({rec_lots * 100:,} lembar) | "
f"Total Modal (+Fee): {format_price(total_buy_rp, ticker)} | "
f"Maksimal Risiko Jika Kena SL: {format_price(rec_lots * 100 * risk_per_share_0, ticker)}"
)
if rec_lots > 0 and is_idx_stock(ticker) and st.button(
"📥 Catat ke Portfolio (1 Klik)", use_container_width=True,
type="primary", key="btn_save_port_tab0"
):
status_upsert = upsert_portfolio_position(
ticker=ticker,
entry_date=wib_today().strftime('%Y-%m-%d'),
entry_price=float(entry_0),
shares=int(rec_lots * 100)
)
if status_upsert == "averaged":
st.toast(f"🔄 {ticker} +{rec_lots} Lot digabung (Average Price + Fee 0.15%)!", icon="💼")
else:
st.toast(f"✅ {ticker} {rec_lots} Lot dicatat ke Portfolio (+Fee 0.15%)!", icon="💼")
else:
st.warning("Jarak Entry dan Stop Loss terlalu rapat untuk menghitung lot.")
with st.expander("🧠 Alasan Lengkap & Konfirmasi Multi-Timeframe", expanded=True):
for r in xai_reasons_main:
st.markdown(r)
st.markdown(
f"🧭 Tren Multi-Timeframe: Daily {mtf_main['Daily']} | Weekly {mtf_main['Weekly']} | Monthly {mtf_main['Monthly']}  |  "
f"🏦 Smart Money: {sig_main['smart_status']} ({sig_main['smart_score']}/5)"
)
if not is_index_ticker(ticker):
with st.expander("📰 Radar Berita Saham Terkini (Google News ID)", expanded=False):
if news_items_main:
for item in news_items_main:
st.markdown(f"- {item['sentiment']} {item['title']} {item['date']}")
else:
st.caption("Tidak ada berita terbaru yang ditemukan dari sumber ekonomi Indonesia saat ini.")

========== TAB 1: GRAFIK ==========

with tab1:
st.subheader("Candlestick Chart dengan Volume")
show_bb = st.checkbox("Tampilkan Bollinger Bands (20, 2)", value=False, key="show_bb_tab1")
chart_data = data.tail(MAX_CHART_POINTS) if len(data) > MAX_CHART_POINTS else data
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])
fig.add_trace(go.Candlestick(x=chart_data.index, open=chart_data['Open'], high=chart_data['High'],
low=chart_data['Low'], close=chart_data['Close'], name="Price",
showlegend=False), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['SMA20'], name="SMA20", line=dict(width=1), showlegend=True), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['SMA50'], name="SMA50", line=dict(width=1), showlegend=True), row=1, col=1)
if show_bb and 'BB_upper' in chart_data.columns and 'BB_lower' in chart_data.columns:
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['BB_upper'], name="BB Upper", line=dict(dash='dot', width=1, color='gray'), showlegend=True), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['BB_lower'], name="BB Lower", line=dict(dash='dot', width=1, color='gray'), showlegend=True), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['support'], name="Support", line=dict(dash='dash', width=1), showlegend=True), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['resistance'], name="Resistance", line=dict(dash='dash', width=1), showlegend=True), row=1, col=1)
if 'VWAP' in chart_data.columns and chart_data['VWAP'].notna().any():
fig.add_trace(go.Scatter(
x=chart_data.index, y=chart_data['VWAP'], name="VWAP20",
line=dict(width=1.6, color='purple', dash='dashdot'), showlegend=True
), row=1, col=1)
vol_data = chart_data['Volume'] if 'Volume' in chart_data.columns else pd.Series(0, index=chart_data.index)
fig.add_trace(go.Bar(x=chart_data.index, y=vol_data, name="Volume", marker_color='lightblue', showlegend=True), row=2, col=1)
fig.update_layout(height=600, title_text=f"{ticker} - Candlestick & Volume", showlegend=True, hovermode='x unified')
fig.update_xaxes(title_text="Tanggal", row=2, col=1)
fig.update_yaxes(title_text="Harga", row=1, col=1)
fig.update_yaxes(title_text="Volume", row=2, col=1)
st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
st.subheader("RSI (14) & MACD")
col_r, col_m = st.columns(2)
with col_r:
st.line_chart(data['RSI'].tail(100))
st.caption("RSI < 35: Oversold | >70: Overbought")
with col_m:
st.line_chart(data[['MACD', 'MACD_signal']].tail(100))
st.caption("MACD > Signal: Bullish")
st.subheader("AD, CMF & ATR")
col_ad, col_cmf, col_atr = st.columns(3)
with col_ad:
st.line_chart(data['AD'].tail(100))
st.caption("Akumulasi/Distribusi")
with col_cmf:
st.line_chart(data['CMF'].tail(100))
st.caption("Chaikin Money Flow")
with col_atr:
if 'ATR' in data.columns and data['ATR'].notna().any():
st.line_chart(data['ATR'].tail(100))
else:
st.info("Data ATR belum cukup (< 14 bar).")
st.caption("ATR (14) — Volatilitas")
if 'VWAP' in data.columns:
st.subheader("VWAP (20 bar) vs Harga")
vwap_chart = data[['Close', 'VWAP']].tail(100)
st.line_chart(vwap_chart)
st.caption("Harga di atas VWAP = tekanan beli institusi | di bawah VWAP = tekanan jual")
