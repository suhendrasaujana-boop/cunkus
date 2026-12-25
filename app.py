
# ========== SMART MARKET DASHBOARD (ENHANCED & OPTIMIZED) ==========
import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import plotly.graph_objects as go
import numpy as np
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any
from plotly.subplots import make_subplots
import os
import json
import gc
import joblib

# ========== PAGE CONFIG WAJIB PALING ATAS ==========
st.set_page_config(
    layout="wide",
    page_title="Smart Market Dashboard",
    page_icon="📊",
    menu_items={'Get Help': None, 'Report a bug': None, 'About': None}
)

# ========== IMPORT OPSIONAL ==========
try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ========== DETEKSI ENVIRONMENT & KONSTANTA ==========
IS_CLOUD = (
    os.environ.get('STREAMLIT_SHARING_MODE', '').lower() == 'sharing'
    or os.path.exists('/mount/src')
)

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
PORTFOLIO_LOCAL_FILE = "portfolio_local.json"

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

SECTOR_MAP = {
    "Bank": ["BBRI", "BMRI", "BBCA", "BBNI"],
    "Mining": ["ADRO", "ITMG", "ANTM", "MDKA", "PTBA"],
    "Telco": ["TLKM", "EXCL", "ISAT"],
    "Consumer": ["ICBP", "INDF", "UNVR", "CPIN", "JPFA"],
    "Auto": ["ASII"],
    "Cement": ["SMGR"],
    "Energy": ["UNTR", "PGAS", "MEDC"],
}

# ========== HELPER: TIMEFRAME & PERSISTENCE ==========
def get_lookback_window(timeframe: str) -> int:
    return {"1d": 20, "1wk": 12, "1mo": 6}.get(timeframe, 20)

def get_forward_days(timeframe: str) -> int:
    return {"1d": 5, "1wk": 4, "1mo": 1}.get(timeframe, 5)

def load_local_portfolio() -> List[Dict[str, Any]]:
    if IS_CLOUD or not os.path.exists(PORTFOLIO_LOCAL_FILE):
        return []
    try:
        with open(PORTFOLIO_LOCAL_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []

def save_local_portfolio(portfolio_data: List[Dict[str, Any]]) -> None:
    if IS_CLOUD:
        return
    try:
        with open(PORTFOLIO_LOCAL_FILE, "w", encoding="utf-8") as f:
            json.dump(portfolio_data, f, indent=2)
    except Exception:
        pass

# ========== SESSION STATE ==========
if 'last_resistance' not in st.session_state:
    st.session_state.last_resistance = None
if 'last_breakout_notify_time' not in st.session_state:
    st.session_state.last_breakout_notify_time = None
if 'last_volume_notify_time' not in st.session_state:
    st.session_state.last_volume_notify_time = None
if 'portfolio' not in st.session_state:
    st.session_state.portfolio = load_local_portfolio()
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

# ========== FUNGSI BANTU ==========
def safe_last(series, default=0.0):
    if series is None:
        return default
    if isinstance(series, pd.DataFrame):
        if series.empty:
            return default
        series = series.iloc[:, 0] if series.shape[1] > 1 else series.squeeze()
    if isinstance(series, pd.Series):
        if len(series) == 0:
            return default
        val = series.iloc[-1]
        return default if pd.isna(val) else val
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

def has_volume(volume: pd.Series) -> bool:
    return volume is not None and isinstance(volume, pd.Series) and volume.sum() > 0

def safe_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()

def fix_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if ticker.startswith('^') or ticker.endswith('.JK'):
        return ticker
    return ticker + '.JK'

def upsert_portfolio_position(ticker: str, entry_date: str, entry_price: float,
                              shares: int, buy_fee: float = 0.0015) -> str:
    net_entry_price = float(entry_price) * (1.0 + buy_fee)
    for item in st.session_state.portfolio:
        if item['ticker'] == ticker:
            old_shares = int(item['shares'])
            old_cost = float(item['entry_price']) * old_shares
            new_cost = net_entry_price * int(shares)
            total_shares = old_shares + int(shares)
            item['entry_price'] = round((old_cost + new_cost) / total_shares, 2)
            item['shares'] = total_shares
            item['entry_date'] = entry_date
            save_local_portfolio(st.session_state.portfolio)
            return "averaged"
    st.session_state.portfolio.append({
        'ticker': ticker,
        'entry_date': entry_date,
        'entry_price': round(net_entry_price, 2),
        'shares': int(shares)
    })
    save_local_portfolio(st.session_state.portfolio)
    return "added"

# ========== FRAKSI HARGA BEI ==========
def round_idx_tick(price: float, ticker: str = "", mode: str = "nearest") -> float:
    if price is None or pd.isna(price) or price <= 0:
        return 0.0
    if ticker and not ticker.upper().endswith(".JK"):
        return round(float(price), 2)
    if price < 200:
        tick = 1
    elif price < 500:
        tick = 2
    elif price < 2000:
        tick = 5
    elif price < 5000:
        tick = 10
    else:
        tick = 25
    if mode == "floor":
        return float(np.floor(price / tick) * tick)
    elif mode == "ceil":
        return float(np.ceil(price / tick) * tick)
    return float(round(price / tick) * tick)

# ========== FUNDAMENTAL SUMMARY & DETAILS (TERPADU) ==========
@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_details(ticker: str) -> Dict[str, Any]:
    if not ticker or ticker.startswith("^"):
        return {}
    try:
        info = yf.Ticker(ticker).info
        if not isinstance(info, dict) or len(info) == 0:
            return {}

        div_yield = info.get("dividendYield")
        div_yield_pct = None
        if div_yield is not None:
            try:
                dy = float(div_yield)
                div_yield_pct = dy * 100 if abs(dy) <= 1.0 else dy
            except (TypeError, ValueError):
                pass

        roe = info.get("returnOnEquity")
        roe_pct = None
        if roe is not None:
            try:
                r = float(roe)
                roe_pct = r * 100 if abs(r) <= 1.0 else r
            except (TypeError, ValueError):
                pass

        return {
            "PER": float(info["trailingPE"]) if info.get("trailingPE") is not None else None,
            "PBV": float(info["priceToBook"]) if info.get("priceToBook") is not None else None,
            "MarketCap": float(info["marketCap"]) if info.get("marketCap") is not None else None,
            "DivYield": div_yield_pct,
            "ROE": roe_pct,
            "sector": info.get("sector"),
            "roa": info.get("returnOnAssets"),
            "debt_to_equity": info.get("debtToEquity"),
            "profit_margin": info.get("profitMargins"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
        }
    except Exception:
        return {}

def evaluate_fundamental_adjustment(fund: Dict[str, Any]) -> Tuple[float, str]:
    if not fund:
        return 0.0, "ℹ️ Data fundamental tidak tersedia (menggunakan 100% teknikal & ML)."

    per = fund.get("PER")
    pbv = fund.get("PBV")
    roe = fund.get("ROE")

    if per is not None and per <= 0:
        return -10.0, "⚠️ Fundamental Lemah: Perusahaan tercatat rugi (PER negatif), skor dikurangi 10%."

    if pbv is not None and pbv > 8.0:
        if roe is None:
            return 0.0, f"ℹ️ PBV tinggi ({pbv:.2f}x) tetapi data ROE tidak tersedia — tidak ada penalti."
        if roe < 5.0:
            return -5.0, f"⚠️ Valuasi Mahal: PBV {pbv:.2f}x tinggi dengan ROE {roe:.2f}% rendah, skor dikurangi 5%."
Use code with caution.
return 0.0, f"✅ Valuasi tinggi (PBV {pbv:.2f}x) tapi ROE {roe:.2f}% sehat — dianggap wajar (growth)."
if per is not None and 0 < per <= 15.0 and pbv is not None and 0 < pbv <= 2.0:
return 5.0, "✅ Fundamental Sehat & Murah (PER ≤ 15, PBV ≤ 2), skor ditambah 5%."
return 0.0, "✅ Fundamental Netral / Wajar."

========== BREAKOUT & NOTIFIKASI ==========

def breakout_status(df: pd.DataFrame) -> Dict[str, Any]:
if df is None or df.empty or len(df) < 2:
return {"state": "no_data", "excess": 0.0, "threshold": 0.0}
last_close = safe_last(df['Close'])
prev_resistance = df['resistance'].iloc[-2]
if prev_resistance is None or pd.isna(prev_resistance) or prev_resistance <= 0:
return {"state": "no_data", "excess": 0.0, "threshold": 0.0}
atr = safe_last(df['ATR'], 0.0) if 'ATR' in df.columns else 0.0
threshold = max(prev_resistance * BREAKOUT_MIN_PCT,
BREAKOUT_ATR_MULT * atr if atr > 0 else 0.0)
excess = last_close - prev_resistance
if excess > threshold:
return {"state": "confirmed", "excess": excess, "threshold": threshold,
"excess_pct": excess / prev_resistance * 100,
"resistance": prev_resistance, "atr": atr}
elif excess > 0:
return {"state": "pending", "excess": excess, "threshold": threshold,
"excess_pct": excess / prev_resistance * 100,
"resistance": prev_resistance, "atr": atr}
return {"state": "none", "excess": excess, "threshold": threshold,
"resistance": prev_resistance, "atr": atr}
def should_notify_breakout(current_price: float, resistance: float,
atr: float = 0.0, min_pct: float = BREAKOUT_MIN_PCT) -> bool:
if resistance is None or pd.isna(resistance) or resistance <= 0 or pd.isna(current_price):
return False
threshold = max(resistance * min_pct, BREAKOUT_ATR_MULT * atr if atr > 0 else 0.0)
if current_price <= resistance + threshold:
return False
if st.session_state.last_resistance is None or resistance > st.session_state.last_resistance:
return True
if st.session_state.last_breakout_notify_time is None:
return True
cooldown = timedelta(hours=st.session_state.user_breakout_cooldown_hours)
return datetime.now() - st.session_state.last_breakout_notify_time > cooldown
def should_notify_volume_spike(volume_ratio: float) -> bool:
if volume_ratio is None or pd.isna(volume_ratio) or volume_ratio <= st.session_state.user_volume_spike_threshold:
return False
if st.session_state.last_volume_notify_time is None:
return True
cooldown = timedelta(hours=st.session_state.user_volume_cooldown_hours)
return datetime.now() - st.session_state.last_volume_notify_time > cooldown
def show_notification(message: str, type: str = "toast", icon: str = "ℹ️"):
if type == "toast" and hasattr(st, 'toast'):
st.toast(message, icon=icon)
elif type == "success":
st.success(message)
elif type == "warning":
st.warning(message)
else:
st.info(message)
@st.cache_data(ttl=21600, show_spinner=False)
def check_upcoming_corporate_event(ticker: str) -> Optional[str]:
if not ticker or not ticker.upper().endswith(".JK"):
return None
try:
cal = yf.Ticker(ticker).calendar
if isinstance(cal, pd.DataFrame):
if cal.empty:
return None
cal = cal.iloc[0].to_dict()
if not isinstance(cal, dict) or len(cal) == 0:
return None
today = date.today()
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
alerts.append(f"{label_id} ({target_dt.strftime('%d %b %Y')}, {diff_days} hari lagi)")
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

========== ADX REGIME, XAI & DYNAMIC SIZING ==========

def detect_market_regime(df: pd.DataFrame) -> Dict[str, Any]:
if df is None or len(df) < 20:
return {"regime": "Unknown", "adx": 0.0, "adj": 0.0,
"desc": "ℹ️ Data belum cukup untuk hitung ADX."}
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
return {
"regime": "Transisi Tren", "adx": adx_val, "adj": 0.0,
"desc": f"⚖️ Rezim Transisi (ADX {adx_val:.1f}): Momentum tren mulai terbentuk."
}
def generate_xai_explanation(breakdown: Dict[str, float], macro_status: str,
fund_adj: float = 0.0, regime_adj: float = 0.0) -> List[str]:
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
reasons.append(f"🟢 Fundamental: Memberi bonus {fund_adj:+.1f}% (valuasi menarik).")
elif fund_adj < 0:
reasons.append(f"🔴 Fundamental: Memberi penalti {fund_adj:+.1f}% (valuasi/rugi).")
if regime_adj > 0:
reasons.append(f"🟢 Rezim ADX: Trending kuat menambah {regime_adj:+.1f}%.")
elif regime_adj < 0:
reasons.append(f"🔴 Rezim ADX: Sideways mengurangi {regime_adj:+.1f}%.")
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
risk = round(max_risk * 0.25, 2)
return risk, f"Mode Defensif ({risk:.1f}% risiko modal — disarankan Wait & See)"

========== LOAD DATA ==========

def _period_for_timeframe(timeframe: str) -> str:
if timeframe == "1mo":
return "10y"
if timeframe == "1wk":
return "5y"
return DATA_PERIOD
@st.cache_data(ttl=CACHE_TTL, max_entries=20)
def load_data(ticker: str, timeframe: str) -> pd.DataFrame:
fetch_period = _period_for_timeframe(timeframe)
try:
df = yf.download(ticker, period=fetch_period, interval="1d",
progress=False, auto_adjust=False)
if df.empty or len(df) < 2:
return pd.DataFrame()
if isinstance(df.columns, pd.MultiIndex):
df.columns = df.columns.get_level_values(0)
if 'Volume' not in df.columns:
df['Volume'] = 0
df.index = pd.to_datetime(df.index)
if timeframe == "1wk":
df = df.resample('W-FRI').agg({
'Open': 'first', 'High': 'max', 'Low': 'min',
'Close': 'last', 'Volume': 'sum'
}).dropna()
elif timeframe == "1mo":
df = df.resample('ME').agg({
'Open': 'first', 'High': 'max', 'Low': 'min',
'Close': 'last', 'Volume': 'sum'
}).dropna()
if len(df) > MAX_CHART_POINTS * 2:
df = df.tail(MAX_CHART_POINTS * 2)
df = df.dropna(how='all')
if 'Volume' in df.columns:
df['Volume'] = df['Volume'].fillna(0)
return df
except Exception as e:
st.error(f"Error loading data for {ticker}: {e}")
return pd.DataFrame()

========== SMART MONEY (TERPUSAT - TANPA DUPLIKASI) ==========

def analyze_smart_money(df: pd.DataFrame) -> Dict[str, Any]:
if df is None or df.empty or len(df) < 20:
return {
"raw_score": 0, "norm_score": 0.5, "status": "Data Tidak Cukup",
"cmf_ok": False, "ad_ok": False, "vol_ok": False, "price_ok": False
}
cmf_ok = bool(safe_last(df['CMF']) > 0)
ad_ok = bool(len(df) >= 5 and safe_last(df['AD']) > df['AD'].iloc[-5])
vol_ok = bool(has_volume(df['Volume']) and safe_last(df['Volume']) > safe_last(df['Volume_MA']) * 1.5)
price_ok = bool(safe_last(df['Close']) > safe_last(df['SMA20']))
score = int(cmf_ok) + int(ad_ok) + int(vol_ok) + int(price_ok)
if score >= 3:
status = "Accumulation"
elif score == 2:
status = "Neutral"
else:
status = "Distribution"
return {
"raw_score": score,
"norm_score": score / 4.0,
"status": status,
"cmf_ok": cmf_ok,
"ad_ok": ad_ok,
"vol_ok": vol_ok,
"price_ok": price_ok
}

========== SCANNER MULTI-FAKTOR ==========

@st.cache_data(ttl=SCANNER_CACHE_TTL, max_entries=5)
def scan_market_fast(tickers: List[str]) -> pd.DataFrame:
try:
all_data = yf.download(tickers, period="3mo", interval="1d", group_by="ticker",
progress=False, threads=True)
if all_data is None or all_data.empty:
return pd.DataFrame()
is_multi = isinstance(all_data.columns, pd.MultiIndex)
rows = []
for ticker in tickers:
try:
if is_multi:
if ticker not in all_data.columns.get_level_values(0):
continue
df = all_data[ticker].copy()
else:
df = all_data.copy()
df = df.dropna()
if len(df) < 25:
continue
df = add_indicators(df, "1d")
close_last = safe_last(df['Close'])
sma20_last = safe_last(df['SMA20'])
sma50_last = safe_last(df['SMA50'])
rsi_last = safe_last(df['RSI'], 50.0)
sm = analyze_smart_money(df)
avg_val_m = (close_last * safe_last(df['Volume_MA'])) / 1e9  # dalam Miliar Rp
# Skor Komposit Scanner (0 - 100)
trend_pts = (20 if close_last > sma20_last else 0) + (15 if sma20_last > sma50_last else 0)
sm_pts = sm["norm_score"] * 30  # maksimal 30 poin
mom_pts = 20 if (40 <= rsi_last <= 68) else (15 if rsi_last < 35 else 5)
liq_pts = 15 if avg_val_m >= 5.0 else (10 if avg_val_m >= 1.0 else 0)
total_scan_score = round(trend_pts + sm_pts + mom_pts + liq_pts, 1)
rows.append([
ticker,
round(close_last, 0),
round(rsi_last, 1),
sm["status"],
round(avg_val_m, 2),
total_scan_score
])
except Exception:
continue
return pd.DataFrame(rows, columns=["Ticker", "Harga", "RSI", "Smart Money", "Likuiditas (M)", "Skor Scanner"])
except Exception as e:
st.error(f"Scanner error: {e}")
return pd.DataFrame()

========== INDIKATOR ==========

def add_indicators(df: pd.DataFrame, timeframe: str = "1d") -> pd.DataFrame:
if df.empty:
return df
close = df['Close']
if 'Volume' in df.columns and has_volume(df['Volume']):
volume = df['Volume']
else:
volume = pd.Series(0, index=df.index)
df['Volume'] = 0
df['SMA20'] = safe_sma(close, 20)
df['SMA50'] = safe_sma(close, 50)
df['RSI'] = ta.momentum.rsi(close, window=14) if len(df) >= 14 else 50.0
if len(df) >= 26:
macd = ta.trend.MACD(close)
df['MACD'] = macd.macd()
df['MACD_signal'] = macd.macd_signal()
else:
df['MACD'] = np.nan
df['MACD_signal'] = np.nan
df['Volume_MA'] = volume.rolling(20, min_periods=1).mean() if has_volume(volume) else 0.0
lookback = get_lookback_window(timeframe)
df['support'] = df['Low'].rolling(lookback, min_periods=1).quantile(0.05)
df['resistance'] = df['High'].rolling(lookback, min_periods=1).quantile(0.95)
close_min = close.rolling(lookback, min_periods=1).min()
close_max = close.rolling(lookback, min_periods=1).max()
df['support'] = np.maximum(df['support'], close_min * 0.75).fillna(close)
df['resistance'] = np.minimum(df['resistance'], close_max * 1.30).fillna(close)
try:
df['AD'] = ta.volume.acc_dist_index(df['High'], df['Low'], df['Close'], df['Volume'], fillna=True) if has_volume(volume) else 0.0
except Exception:
df['AD'] = 0.0
try:
df['CMF'] = ta.volume.chaikin_money_flow(df['High'], df['Low'], df['Close'], df['Volume'], window=20, fillna=True) if has_volume(volume) else 0.0
except Exception:
df['CMF'] = 0.0
if len(df) >= 20:
bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
df['BB_upper'] = bb.bollinger_hband()
df['BB_middle'] = bb.bollinger_mavg()
df['BB_lower'] = bb.bollinger_lband()
else:
df['BB_upper'] = df['BB_middle'] = df['BB_lower'] = np.nan
try:
if len(df) >= 14 and 'High' in df.columns and 'Low' in df.columns:
df['ATR'] = ta.volatility.average_true_range(
df['High'].ffill().bfill(), df['Low'].ffill().bfill(), df['Close'].ffill().bfill(), window=14
)
else:
df['ATR'] = np.nan
except Exception:
df['ATR'] = np.nan
indicator_cols = ['SMA20', 'SMA50', 'RSI', 'MACD', 'MACD_signal',
'Volume_MA', 'AD', 'CMF', 'BB_upper', 'BB_middle', 'BB_lower',
'support', 'resistance', 'ATR']
for col in indicator_cols:
if col in df.columns:
df[col] = df[col].ffill()
df['RSI'] = df['RSI'].fillna(50)
for col in ['MACD', 'MACD_signal', 'AD', 'CMF', 'Volume_MA', 'BB_upper', 'BB_middle', 'BB_lower']:
if col in df.columns:
df[col] = df[col].fillna(0)
return df

========== RULE-BASED & MOMENTUM SCORE ==========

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
return int(round(calculate_rule_score_raw(df, volume) * 5))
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

========== ML ENGINE (ANTI DATA LEAKAGE + WALK-FORWARD VALIDATION) ==========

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
def create_labels(df: pd.DataFrame, forward_days: int = 5) -> pd.Series:
future_return = df['Close'].shift(-forward_days) / df['Close'] - 1
label = (future_return > 0).astype(int)
label[future_return.isna()] = -1
return label
def train_validated_ml_model(features: pd.DataFrame, labels: pd.Series, forward_days: int = 5):
"""Melatih model menggunakan TimeSeriesSplit untuk mencegah data leakage dan mengukur akurasi OOS."""
if not SKLEARN_AVAILABLE or len(features) < 60 or labels.nunique() < 2:
return None, None
try:
tscv = TimeSeriesSplit(n_splits=3)
oos_preds, oos_true = [], []
for train_idx, test_idx in tscv.split(features):
# Terapkan embargo gap sebesar forward_days agar label train tidak bocor ke test
if len(train_idx) <= forward_days + 15:
continue
clean_train_idx = train_idx[:-forward_days]
X_tr, y_tr = features.iloc[clean_train_idx], labels.iloc[clean_train_idx]
X_te, y_te = features.iloc[test_idx], labels.iloc[test_idx]
if y_tr.nunique() < 2:
continue
clf = RandomForestClassifier(n_estimators=80, max_depth=5, min_samples_leaf=5, random_state=42)
clf.fit(X_tr, y_tr)
oos_preds.extend(clf.predict(X_te))
oos_true.extend(y_te)
oos_acc = float(accuracy_score(oos_true, oos_preds) * 100) if len(oos_true) >= 10 else None
base_rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=5, random_state=42)
if len(features) >= 100 and labels.value_counts().min() >= 10:
final_model = CalibratedClassifierCV(base_rf, method='sigmoid', cv=TimeSeriesSplit(n_splits=3))
else:
final_model = base_rf
final_model.fit(features, labels)
return final_model, oos_acc
except Exception:
return None, None
def ml_prediction_score(df: pd.DataFrame, volume: pd.Series, ticker: str,
timeframe: str = "1d") -> Tuple[float, Optional[float]]:
if not SKLEARN_AVAILABLE or df.empty or len(df) < 60:
return 0.5, None
forward_days = get_forward_days(timeframe)
sig = f"{ticker}:{timeframe}:{len(df)}:{safe_last(df['Close'], 0):.4f}"
cache_key = f"ml_pred_v2{ticker}_{timeframe}"
cached = st.session_state.get(cache_key)
if cached and cached.get('sig') == sig:
return cached['prob'], cached.get('oos_acc')
features = extract_standardized_features(df, volume)
labels = create_labels(df, forward_days)
valid = labels >= 0
X, y = features[valid], labels[valid]
if len(X) < 50:
return 0.5, None
model, oos_acc = train_validated_ml_model(X, y, forward_days=forward_days)
if model is None:
return 0.5, None
latest = features.iloc[-1:].fillna(0)
try:
prob = float(model.predict_proba(latest)[0][1])
except Exception:
return 0.5, oos_acc
st.session_state[cache_key] = {'sig': sig, 'prob': prob, 'oos_acc': oos_acc}
return prob, oos_acc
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

========== MACRO & SECTOR ROTATION (BATCH OPTIMIZED) ==========

@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_macro_data_async():
empty = pd.Series(dtype=float)
tickers = ["^JKSE", "USDIDR=X", "^IXIC"]
try:
raw = yf.download(tickers, period="5d", progress=False,
auto_adjust=False, group_by="ticker", threads=True)
except Exception:
return empty, empty, empty
if raw is None or raw.empty:
return empty, empty, empty
def _extract(ticker):
try:
sub = raw[ticker] if isinstance(raw.columns, pd.MultiIndex) else raw
if 'Close' not in sub.columns:
return empty
s = sub['Close']
if isinstance(s, pd.DataFrame):
s = s.iloc[:, 0]
return s.dropna()
except Exception:
return empty
return _extract("^JKSE"), _extract("USDIDR=X"), _extract("^IXIC")
@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_macro_signal():
try:
ihsg, usd, nasdaq = get_macro_data_async()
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
return "Risk OFF", score
except Exception:
return "Neutral", 1
def get_macro_score_normalized() -> float:
macro_status, _ = get_macro_signal()
return {"Risk ON": 1.0, "Neutral": 0.5}.get(macro_status, 0.0)
@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_sector_rotation():
"""Mengunduh seluruh saham sektor dalam 1 batch request untuk kecepatan maksimal."""
all_tickers = [f"{t}.JK" for stocks in SECTOR_MAP.values() for t in stocks]
sector_perf = {}
try:
raw = yf.download(all_tickers, period="5d", interval="1d",
progress=False, auto_adjust=False, group_by="ticker", threads=True)
if raw is None or raw.empty:
return "Neutral", sector_perf
is_multi = isinstance(raw.columns, pd.MultiIndex)
for sector, stocks in SECTOR_MAP.items():
returns = []
for s in stocks:
t_jk = f"{s}.JK"
try:
if is_multi and t_jk not in raw.columns.get_level_values(0):
continue
sub = raw[t_jk] if is_multi else raw
close = sub['Close'].dropna()
if len(close) < 2 or close.iloc[0] == 0:
continue
ret = (float(close.iloc[-1]) - float(close.iloc[0])) / float(close.iloc[0])
returns.append(ret)
except Exception:
continue
if returns:
sector_perf[sector] = sum(returns) / len(returns)
except Exception:
return "Neutral", sector_perf
if not sector_perf:
return "Neutral", sector_perf
best = max(sector_perf, key=sector_perf.get)
return best, sector_perf
@st.cache_data(ttl=120, show_spinner=False)
def get_portfolio_current_prices(tickers: List[str]) -> Dict[str, Optional[float]]:
if not tickers:
return {}
try:
data = yf.download(tickers, period="1d", interval="1d",
progress=False, auto_adjust=False,
group_by="ticker", threads=True)
if data is None or data.empty:
return {t: None for t in tickers}
out = {}
is_multi = isinstance(data.columns, pd.MultiIndex)
for t in tickers:
try:
sub = data[t] if is_multi else data
close = sub['Close'].dropna()
out[t] = None if len(close) == 0 or pd.isna(close.iloc[-1]) else float(close.iloc[-1])
except Exception:
out[t] = None
return out
except Exception as e:
st.error(f"Error fetching portfolio prices: {e}")
return {t: None for t in tickers}

========== BACKTEST (DENGAN FRAKSI BEI & SHARPE RATIO) ==========

def backtest_strategy(df, ticker="", initial_capital=1000000, rsi_buy=35, rsi_sell=70,
sma_period=20, buy_comm=0.0015, sell_comm=0.0025):
if df.empty or len(df) < 50:
return None
df = df.copy()
df['sma'] = df['Close'].rolling(sma_period).mean().fillna(df['Close'])
df['rsi'] = ta.momentum.rsi(df['Close'], window=14).fillna(50)
df['buy_signal'] = (df['rsi'] < rsi_buy) & (df['Close'] > df['sma'])
df['sell_signal'] = (df['rsi'] > rsi_sell) | (df['Close'] < df['sma'])
position = 0
cash = initial_capital
trades = []
equity_curve = [initial_capital]
equity_dates = [df.index[0]]
realized_pnls = []
pending_entry = None
for i in range(1, len(df)):
raw_price = df['Close'].iloc[i]
if df['buy_signal'].iloc[i] and position == 0:
exec_price = round_idx_tick(raw_price, ticker, mode="ceil")
if exec_price > 0:
shares_bought = cash / (exec_price * (1 + buy_comm))
pending_entry = (exec_price, shares_bought, cash)
position = shares_bought
cash = 0
trades.append(('BUY', df.index[i], exec_price))
elif df['sell_signal'].iloc[i] and position > 0:
exec_price = round_idx_tick(raw_price, ticker, mode="floor")
proceeds = position * exec_price * (1 - sell_comm)
if pending_entry is not None:
realized_pnls.append(proceeds - pending_entry[2])
pending_entry = None
cash = proceeds
position = 0
trades.append(('SELL', df.index[i], exec_price))
pos_value = position * raw_price * (1 - sell_comm) if position > 0 else 0
equity_curve.append(cash + pos_value)
equity_dates.append(df.index[i])
if position > 0:
final_price = round_idx_tick(df['Close'].iloc[-1], ticker, mode="floor")
proceeds = position * final_price * (1 - sell_comm)
if pending_entry is not None:
realized_pnls.append(proceeds - pending_entry[2])
cash = proceeds
trades.append(('SELL', df.index[-1], final_price))
equity_curve[-1] = cash
final_capital = cash
total_return = (final_capital - initial_capital) / initial_capital * 100
first_close = df['Close'].iloc[0]
bh_return = (safe_last(df['Close']) / first_close - 1) * 100 if (pd.notna(first_close) and first_close > 0) else 0
eq = np.array(equity_curve, dtype=float)
running_max = np.maximum.accumulate(eq)
with np.errstate(divide='ignore', invalid='ignore'):
drawdowns = np.where(running_max > 0, (eq - running_max) / running_max, 0.0)
mdd = float(drawdowns.min() * 100)
eq_series = pd.Series(eq)
eq_rets = eq_series.pct_change().dropna()
sharpe_ratio = float((eq_rets.mean() / eq_rets.std()) * np.sqrt(252)) if (len(eq_rets) > 1 and eq_rets.std() > 0) else 0.0
if realized_pnls:
winning = sum(p for p in realized_pnls if p > 0)
losing = abs(sum(p for p in realized_pnls if p < 0))
profit_factor = (winning / losing) if losing > 0 else (float('inf') if winning > 0 else 0.0)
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
'sharpe': sharpe_ratio,
'profit_factor': profit_factor,
'win_rate': win_rate,
'realized_pnls': realized_pnls,
}
@st.cache_data(ttl=CACHE_TTL, max_entries=10)
def get_multi_timeframe_trend(ticker):
daily = load_data(ticker, "1d")
weekly = load_data(ticker, "1wk")
monthly = load_data(ticker, "1mo")
def trend(df):
if df.empty or len(df) < 20:
return "Neutral"
close = df["Close"]
sma20 = close.rolling(20).mean()
if safe_last(close) > safe_last(sma20):
return "Bullish"
elif safe_last(close) < safe_last(sma20):
return "Bearish"
return "Neutral"
return {"Daily": trend(daily), "Weekly": trend(weekly), "Monthly": trend(monthly)}
def get_all_signals(df, volume, ticker):
ai_score = calculate_ai_score(df, volume)
sm_info = analyze_smart_money(df)
smart_score, smart_status = sm_info["raw_score"], sm_info["status"]
macro_status, macro_score = get_macro_signal()
best_sector, _ = get_sector_rotation()
confidence = ai_score * 10
if smart_status == "Accumulation":
confidence += 15
elif smart_status == "Distribution":
confidence -= 15
elif smart_status == "Data Tidak Cukup":
confidence = max(0, confidence - 10)
if macro_status == "Risk ON":
confidence += 10
elif macro_status == "Risk OFF":
confidence -= 10
ticker_sector = get_ticker_sector(ticker)
if ticker_sector is not None and ticker_sector == best_sector:
confidence += 5
confidence = int(round(max(0, min(80, confidence)) * 100 / 80))
return {
'ai_score': ai_score,
'smart_score': smart_score,
'smart_status': smart_status,
'smart_details': sm_info,
'macro_status': macro_status,
'macro_score': macro_score,
'best_sector': best_sector,
'confidence': confidence
}
def ensemble_ai_score(df: pd.DataFrame, volume: pd.Series, ticker: str,
timeframe: str = "1d") -> Tuple[float, Dict]:
rule_score = calculate_rule_score_raw(df, volume)
ml_oos_acc = None
if st.session_state.global_ml_model is not None:
ml_prob = get_global_ml_probability(
df, volume, st.session_state.global_ml_model,
st.session_state.global_feature_names
)
else:
ml_prob, ml_oos_acc = ml_prediction_score(df, volume, ticker, timeframe=timeframe)
sm_info = analyze_smart_money(df)
smart_score = sm_info["norm_score"]
macro_score = get_macro_score_normalized()
reward_score = momentum_reward_score(df, lookback=20)
w_rule, w_ml, w_smart, w_macro, w_reward = 0.25, 0.25, 0.20, 0.20, 0.10
final = (w_rule * rule_score + w_ml * ml_prob + w_smart * smart_score +
w_macro * macro_score + w_reward * reward_score) * 100
final = float(np.clip(final, 0, 100))
breakdown = {
"rule": rule_score * 100,
"ml": ml_prob * 100,
"ml_oos_acc": ml_oos_acc,
"smart": smart_score * 100,
"macro": macro_score * 100,
"reward": reward_score * 100
}
return final, breakdown

========== PORTFOLIO OPTIMIZER HELPERS ==========

@st.cache_data(ttl=1800, max_entries=5)
def get_portfolio_returns(tickers_tuple: Tuple[str, ...], period: str = "1y"):
tickers = list(tickers_tuple)
try:
data = yf.download(tickers, period=period, interval="1d", progress=False, auto_adjust=False)
except Exception:
return pd.DataFrame()
if data is None or data.empty or ('Close' not in data.columns and not isinstance(data.columns, pd.MultiIndex)):
return pd.DataFrame()
try:
close_data = data['Close']
except KeyError:
return pd.DataFrame()
if isinstance(close_data, pd.Series):
close_data = close_data.to_frame()
return pd.DataFrame() if close_data.empty else close_data.pct_change().dropna()
def portfolio_statistics(weights, returns, cov_matrix):
port_return = np.sum(returns.mean() * weights) * 252
port_var = np.dot(weights.T, np.dot(cov_matrix * 252, weights))
port_vol = float(np.sqrt(max(0.0, port_var)))
sharpe = port_return / port_vol if port_vol > 0 else 0
return port_return, port_vol, sharpe
def negative_sharpe(weights, mean_returns, cov_matrix):
port_return = np.sum(mean_returns * weights) * 252
port_var = np.dot(weights.T, np.dot(cov_matrix * 252, weights))
port_vol = float(np.sqrt(max(0.0, port_var)))
return -(port_return / port_vol) if port_vol > 0 else 0
def optimize_portfolio(returns):
n_assets = len(returns.columns)
init_weights = np.array([1/n_assets] * n_assets)
bounds = tuple((0, 1) for _ in range(n_assets))
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
result = minimize(negative_sharpe, init_weights, args=(returns.mean().values, returns.cov().values),
method='SLSQP', bounds=bounds, constraints=constraints,
options={'maxiter': 1000, 'ftol': 1e-9})
return result.x if result.success else init_weights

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
help="Contoh: BBCA, BBRI, ASII, atau ^JKSE untuk IHSG.")
ticker = fix_ticker(ticker_input)
_set_ticker_qp(ticker)
if ticker != ticker_input:
st.info(f"Format: {ticker}")
if st.session_state._last_ticker != ticker:
st.session_state._last_ticker = ticker
st.session_state.last_resistance = None
st.session_state.last_breakout_notify_time = None
st.session_state.last_volume_notify_time = None
st.session_state.pop('risk_pct_input_widget', None)
st.session_state.pop('_ai_risk_pct', None)
st.session_state.pop('_ai_risk_note', None)
timeframe = st.selectbox("Timeframe", list(TIMEFRAMES.keys()))
st.markdown("### ⚙️ Pengaturan Alert")
st.slider("Volume spike multiplier", 1.0, 5.0, step=0.1, key="user_volume_spike_threshold")
st.number_input("Breakout cooldown (jam)", 1, 72, key="user_breakout_cooldown_hours")
st.number_input("Volume spike cooldown (jam)", 1, 48, key="user_volume_cooldown_hours")
if st.button("🔄 Refresh Data", use_container_width=True):
st.cache_data.clear()
st.session_state.global_ml_model = None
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
st.caption("Data dari Yahoo Finance | Cache Otomatis")

========== LOAD DATA ==========

with st.spinner("Memuat data..."):
data = load_data(ticker, TIMEFRAMES[timeframe])
if data.empty or len(data) < 5:
st.warning(f"Data tidak cukup untuk {ticker} (minimal 5 periode).")
st.stop()
data = add_indicators(data, timeframe)
if len(data) < 50:
st.warning(
f"⚠️ Data historis terbatas ({len(data)} baris < 50). "
f"SMA50, RSI, ADX, dan ML mungkin kurang akurat."
)

========== ALERT CHECK ==========

volume = data['Volume'] if 'Volume' in data.columns else pd.Series(0, index=data.index)
if len(data) > 1:
current_price = safe_last(data['Close'])
prev_resistance = data['resistance'].iloc[-2]
atr_val_alert = safe_last(data['ATR'], 0.0) if 'ATR' in data.columns and pd.notna(data['ATR'].iloc[-1]) else 0.0
if should_notify_breakout(current_price, prev_resistance, atr_val_alert):
excess_pct = (current_price - prev_resistance) / prev_resistance * 100
show_notification(
f"🚀 CONFIRMED BREAKOUT! +{excess_pct:.2f}% di atas resistance {prev_resistance:.2f}",
"toast", "🚀"
)
st.session_state.last_resistance = prev_resistance
st.session_state.last_breakout_notify_time = datetime.now()
if has_volume(volume):
vol_last = safe_last(volume)
vol_ma = safe_last(data['Volume_MA'])
if vol_ma > 0 and should_notify_volume_spike(vol_last / vol_ma):
show_notification(f"🔥 Volume Spike! {(vol_last / vol_ma):.1f}x", "toast", "⚠️")
st.session_state.last_volume_notify_time = datetime.now()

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
col1, col2, col3, col4 = st.columns(4)
col1.metric("Harga Terakhir", f"{last_close:.2f}", f"{change_pct:.2f}%")
col2.metric("Tertinggi", f"{last_high:.2f}")
col3.metric("Terendah", f"{last_low:.2f}")
col4.metric("ATR (14)", atr_display_str)
fund_summary = get_fundamental_details(ticker)
if fund_summary and any(fund_summary.get(k) is not None for k in ["PER", "PBV", "MarketCap", "DivYield"]):
def _fmt_metric(val, suffix="x", is_pct=False):
if val is None or (isinstance(val, float) and pd.isna(val)):
return "N/A"
return f"{val:.2f}{suffix}" if not is_pct else f"{val:.2f}%"
per_txt = _fmt_metric(fund_summary.get("PER"), "x")
pbv_txt = _fmt_metric(fund_summary.get("PBV"), "x")
mcap_val = fund_summary.get("MarketCap")
mcap_t = f"Rp {mcap_val/1e12:.2f} T" if (mcap_val is not None and not pd.isna(mcap_val)) else "N/A"
div_txt = _fmt_metric(fund_summary.get("DivYield"), "%", is_pct=True)
st.caption(f"🏢 Fundamental: PER: {per_txt} | PBV: {pbv_txt} | Market Cap: {mcap_t} | Div. Yield: {div_txt}")
else:
st.caption("🏢 Fundamental: N/A (indeks atau data Yahoo tidak tersedia)")
ad_val = safe_last(data['AD'])
cmf_val = safe_last(data['CMF'])
ad_status = "Akumulasi" if ad_val > 0 else "Distribusi" if ad_val < 0 else "Netral"
cmf_status = "Akumulasi" if cmf_val > 0 else "Distribusi" if cmf_val < 0 else "Netral"
st.markdown(f"""

📊 Akumulasi/Distribusi (AD): {ad_status} ({ad_val:.2f})   |  
💰 Chaikin Money Flow (CMF20): {cmf_status} ({cmf_val:.3f})   |  
📏 ATR(14): {atr_display_str}

""", unsafe_allow_html=True)
st.markdown("---")

========== HITUNG SKOR UTAMA SEKALI ==========

raw_ens_main, brk_main = ensemble_ai_score(data, volume, ticker, timeframe)
sig_main = get_all_signals(data, volume, ticker)
fund_adj_main, fund_msg_main = evaluate_fundamental_adjustment(fund_summary)
reg_main = detect_market_regime(data)
regime_adj_main = reg_main["adj"]
total_adj_main = fund_adj_main + regime_adj_main
score_main = float(np.clip(raw_ens_main + total_adj_main, 0, 100))
dyn_risk_main, sizing_note_main = get_dynamic_risk_pct(score_main, sig_main['macro_status'], MAX_RISK_PCT_WARNING)
corp_event_msg = check_upcoming_corporate_event(ticker)
xai_reasons_main = generate_xai_explanation(
brk_main, sig_main['macro_status'], fund_adj=fund_adj_main, regime_adj=regime_adj_main
)
mtf_main = get_multi_timeframe_trend(ticker)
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
avg_daily_val = safe_last(data['Close']) * safe_last(data['Volume_MA'])
if avg_daily_val > 0 and avg_daily_val < 1_000_000_000:
st.warning("⚠️ Saham kurang likuid (rata-rata nilai transaksi harian < Rp 1 Miliar).")
if corp_event_msg:
st.warning(corp_event_msg)
c_v1, c_v2, c_v3 = st.columns([1.2, 1.2, 1.6])
with c_v1:
st.metric("Skor Akhir AI", f"{score_main:.1f}%", delta=f"{total_adj_main:+.1f}% Fund/ADX")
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
st.subheader("📋 Rencana Harga Order (Fraksi BEI)")
p_now = safe_last(data['Close'])
sup_0 = safe_last(data['support'], p_now * 0.95)
res_0 = safe_last(data['resistance'], p_now * 1.05)
entry_0 = round_idx_tick((sup_0 + p_now) / 2, ticker, mode="nearest")
if atr_display > 0 and (entry_0 - ATR_STOP_MULT * atr_display) > 0:
sl_0 = round_idx_tick(entry_0 - ATR_STOP_MULT * atr_display, ticker, mode="floor")
else:
sl_0 = round_idx_tick(sup_0 * 0.97, ticker, mode="floor")
tp_0 = round_idx_tick(res_0, ticker, mode="floor")
risk_per_share_0 = entry_0 - sl_0
rr_0 = (tp_0 - entry_0) / risk_per_share_0 if risk_per_share_0 > 0 else 0.0
cp1, cp2, cp3, cp4 = st.columns(4)
cp1.metric("🎯 Area Beli (Entry)", f"Rp {entry_0:,.0f}")
cp2.metric("🛑 Batas Rugi (Stop Loss)", f"Rp {sl_0:,.0f}", delta=f"-{risk_per_share_0:,.0f}/lbr", delta_color="inverse")
cp3.metric("💰 Target Jual (TP 1)", f"Rp {tp_0:,.0f}", delta=f"+{max(0.0, tp_0 - entry_0):,.0f}/lbr")
cp4.metric("⚖️ Risk : Reward", f"1 : {rr_0:.2f}", delta="Ideal (>1:2)" if rr_0 >= 2 else "Ketat (<1:2)")
st.subheader("🧮 Hitung Jumlah Lot Aman (Otomatis)")
ck1, ck2 = st.columns([1, 2])
with ck1:
modal_quick = st.number_input("Masukkan Modal Anda (Rp)", min_value=100_000.0, value=10_000_000.0, step=1_000_000.0, key="quick_modal_tab0")
with ck2:
st.info(f"🤖 Alokasi Risiko AI: {sizing_note_main}")
if risk_per_share_0 > 0 and entry_0 > 0:
max_loss_rp = modal_quick * (dyn_risk_main / 100.0)
rec_shares = int(max_loss_rp / risk_per_share_0)
rec_lots = rec_shares // 100
total_buy_rp = rec_lots * 100 * entry_0
if total_buy_rp > modal_quick:
rec_lots = int(modal_quick // (entry_0 * 100))
total_buy_rp = rec_lots * 100 * entry_0
st.success(
f"✅ Maksimal Beli Aman: {rec_lots:,} Lot ({rec_lots * 100:,} lembar) | "
f"Total Modal Terpakai: Rp {total_buy_rp:,.0f} | "
f"Maksimal Risiko Jika Kena SL: Rp {rec_lots * 100 * risk_per_share_0:,.0f}"
)
if rec_lots > 0:
if st.button("📥 Catat ke Portfolio (1 Klik)", use_container_width=True, type="primary", key="btn_save_port_tab0"):
status_upsert = upsert_portfolio_position(
ticker=ticker,
entry_date=date.today().strftime('%Y-%m-%d'),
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
f"🏦 Smart Money: {sig_main['smart_status']} ({sig_main['smart_score']}/4)"
)

========== TAB 1: GRAFIK ==========

with tab1:
st.subheader("Candlestick Chart dengan Volume")
chart_data = data.tail(MAX_CHART_POINTS) if len(data) > MAX_CHART_POINTS else data
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])
fig.add_trace(go.Candlestick(x=chart_data.index, open=chart_data['Open'], high=chart_data['High'],
low=chart_data['Low'], close=chart_data['Close'], name="Price",
showlegend=False), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['SMA20'], name="SMA20", line=dict(width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['SMA50'], name="SMA50", line=dict(width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['support'], name="Support", line=dict(dash='dash', width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data['resistance'], name="Resistance", line=dict(dash='dash', width=1)), row=1, col=1)
fig.add_trace(go.Bar(x=chart_data.index, y=chart_data['Volume'], name="Volume", marker_color='lightblue'), row=2, col=1)
fig.update_layout(height=600, title_text=f"{ticker} - Candlestick & Volume", showlegend=True, hovermode='x unified')
st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
st.subheader("RSI (14) & MACD")
col_r, col_m = st.columns(2)
with col_r:
st.line_chart(data['RSI'].tail(100))
with col_m:
st.line_chart(data[['MACD', 'MACD_signal']].tail(100))
st.subheader("AD, CMF & ATR")
col_ad, col_cmf, col_atr = st.columns(3)
with col_ad:
st.line_chart(data['AD'].tail(100))
with col_cmf:
st.line_chart(data['CMF'].tail(100))
with col_atr:
st.line_chart(data['ATR'].tail(100))

========== TAB 2: AI SIGNAL (DIRAPIKAN & DILENGKAPI VALIDASI ML) ==========

with tab2:
st.header("🤖 AI Ensemble Breakdown & Model Validation")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Rule Engine (25%)", f"{brk_main['rule']:.1f}%")
oos_txt = f"OOS Acc: {brk_main['ml_oos_acc']:.1f}%" if brk_main.get('ml_oos_acc') is not None else "Global/Per-Ticker"
col2.metric("ML Model (25%)", f"{brk_main['ml']:.1f}%", delta=oos_txt)
col3.metric("Smart Money (20%)", f"{brk_main['smart']:.1f}%")
col4.metric("Macro (20%)", sig_main['macro_status'], delta=f"{brk_main['macro']:.1f}%")
col5.metric("Momentum (10%)", f"{brk_main['reward']:.1f}%")
st.caption(
f"Skor Ensemble Dasar: {raw_ens_main:.1f}% | "
f"Penyesuaian Fundamental: {fund_adj_main:+.1f}% | "
f"Penyesuaian Rezim ADX: {regime_adj_main:+.1f}% → "
f"Skor Akhir: {score_main:.1f}%"
)
st.divider()
col_risk, col_brk = st.columns(2)
with col_risk:
st.subheader("🎯 Risk & Volatility Meter")
returns = data['Close'].pct_change().dropna()
pp = {"1d": 252, "1wk": 52, "1mo": 12}.get(timeframe, 252)
annual_vol = returns.std() * np.sqrt(pp) * 100 if len(returns) > 0 else 0.0
if annual_vol < 15:
st.success(f"Risk Level: LOW ({annual_vol:.1f}% annual)")
elif annual_vol < 30:
st.warning(f"Risk Level: MEDIUM ({annual_vol:.1f}% annual)")
else:
st.error(f"Risk Level: HIGH ({annual_vol:.1f}% annual)")
with col_brk:
st.subheader("🚀 Breakout & Volume Status")
bs = breakout_status(data)
if bs['state'] == "confirmed":
st.success(f"✅ CONFIRMED BREAKOUT (+{bs['excess_pct']:.2f}% di atas resistance {bs['resistance']:.2f})")
elif bs['state'] == "pending":
st.warning(f"⚠️ Breakout Pending: +{bs['excess_pct']:.2f}% (butuh threshold {bs['threshold']:.2f})")
else:
st.info("Belum ada breakout di atas resistance.")
with st.expander("📖 Metodologi AI & Walk-Forward Validation", expanded=False):
st.markdown("""
- Anti-Data Leakage ML: Model RandomForest dievaluasi menggunakan TimeSeriesSplit dengan jarak embargo (forward_days) agar data masa depan tidak bocor ke data latih, serta dikalibrasi menggunakan CalibratedClassifierCV.
- Out-of-Sample (OOS) Accuracy: Menunjukkan persentase ketepatan prediksi historis model pada data yang belum pernah dilihat saat pelatihan.
- Ensemble Score: Menggabungkan Rule Engine (25%), ML Probability (25%), Smart Money (20%), Macro Filter (20%), dan Momentum Reward (10%), lalu disesuaikan dengan Valuasi Fundamental dan Rezim Tren ADX.
""")

========== TAB 3: SCANNER MULTI-FAKTOR ==========

with tab3:
st.subheader("🔥 MULTI-FACTOR MARKET SCANNER")
st.caption("Peringkat emiten berdasarkan kombinasi Tren SMA (35%) + Smart Money (30%) + Momentum RSI (20%) + Likuiditas (15%).")
WATCHLIST_PRESETS = {
"MSCI & Big Caps (Top Likuid)": [
"BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "TLKM.JK",
"ASII.JK", "AMMN.JK", "BREN.JK", "TPIA.JK", "ADRO.JK",
"UNTR.JK", "ICBP.JK", "INDF.JK", "KLBF.JK", "PGAS.JK"
],
"Perbankan & Keuangan": [
"BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "BRIS.JK",
"BBTN.JK", "BDMN.JK", "NISP.JK", "BNGA.JK", "ARTO.JK"
],
"Tambang, Energi & Komoditas": [
"ADRO.JK", "PTBA.JK", "ITMG.JK", "ANTM.JK", "MDKA.JK",
"INCO.JK", "AMMN.JK", "MEDC.JK", "PGAS.JK", "UNTR.JK"
],
"Consumer & Telco": [
"ICBP.JK", "INDF.JK", "UNVR.JK", "KLBF.JK", "MYOR.JK",
"TLKM.JK", "EXCL.JK", "ISAT.JK", "CPIN.JK", "JPFA.JK"
],
"IHSG Blue Chips (Legacy)": IHSG_BLUE_CHIPS,
"Custom (Ketik Sendiri)": []
}
col_w1, col_w2 = st.columns([1, 2])
with col_w1:
selected_preset = st.selectbox("Pilih Daftar Saham", list(WATCHLIST_PRESETS.keys()))
with col_w2:
if selected_preset == "Custom (Ketik Sendiri)":
custom_input = st.text_input(
"Masukkan kode saham (pisahkan dengan koma)",
value="BBCA, BBRI, BMRI, BBNI, AMMN, BREN, ADRO, ANTM"
)
raw_custom = [fix_ticker(t) for t in custom_input.split(",") if t.strip()]
if len(raw_custom) > 15:
st.warning("⚠️ Maksimal 15 saham per scan.")
scan_tickers = raw_custom[:15]
else:
scan_tickers = WATCHLIST_PRESETS[selected_preset]
st.text_input(
"Daftar emiten",
value=", ".join([t.replace(".JK", "") for t in scan_tickers]),
disabled=True,
key=f"preset_preview_{selected_preset}"
)
if st.button("🚀 Scan Sekarang", type="primary", use_container_width=True):
if not scan_tickers:
st.warning("Daftar saham kosong.")
else:
with st.spinner(f"Memindai {len(scan_tickers)} saham..."):
scan_df = scan_market_fast(scan_tickers)
if not scan_df.empty:
sorted_scan = scan_df.sort_values(by=["Skor Scanner", "Likuiditas (M)"], ascending=[False, False])
st.dataframe(sorted_scan, use_container_width=True, hide_index=True)
st.subheader("🎯 TOP 5 PELUANG TERBAIK")
st.dataframe(sorted_scan.head(5), use_container_width=True, hide_index=True)
else:
st.warning("Tidak ada data yang berhasil ditarik.")

========== TAB 4: PORTFOLIO ==========

with tab4:
st.subheader("📁 Portfolio Tracker")
if not IS_CLOUD:
st.caption(f"💾 Penyimpanan otomatis lokal aktif ({PORTFOLIO_LOCAL_FILE}).")
with st.expander("➕ Tambah Posisi Baru"):
col_t1, col_t2, col_t3, col_t4 = st.columns(4)
with col_t1:
ticker_entry = st.text_input("Ticker", key="entry_ticker", help="Contoh: BBCA.JK")
with col_t2:
entry_date = st.date_input("Tanggal Entry", value=date.today())
with col_t3:
entry_price = st.number_input("Harga Entry", min_value=0.0, step=10.0)
with col_t4:
lots_entry = st.number_input("Jumlah Lot (1 Lot = 100 lbr)", min_value=1, step=1)
if st.button("Simpan Posisi"):
if ticker_entry and entry_price > 0 and lots_entry > 0:
clean_t = fix_ticker(ticker_entry)
status_up = upsert_portfolio_position(
ticker=clean_t,
entry_date=entry_date.strftime('%Y-%m-%d'),
entry_price=float(entry_price),
shares=int(lots_entry * 100)
)
st.success(f"Posisi {clean_t} berhasil {'digabung' if status_up == 'averaged' else 'ditambahkan'}!")
st.rerun()
else:
st.error("Isi semua field dengan benar.")
if st.session_state.portfolio:
portfolio_df = pd.DataFrame(st.session_state.portfolio)
unique_tickers = portfolio_df['ticker'].unique().tolist()
current_prices = get_portfolio_current_prices(unique_tickers)
portfolio_df['Lot'] = (portfolio_df['shares'] // 100).astype(int)
portfolio_df['current_price'] = portfolio_df['ticker'].map(current_prices)
net_sell_price = portfolio_df['current_price'] * (1.0 - 0.0025)
portfolio_df['unrealized_pnl'] = (net_sell_price - portfolio_df['entry_price']) * portfolio_df['shares']
portfolio_df['pnl_pct'] = 0.0
mask_pos = portfolio_df['entry_price'] > 0
portfolio_df.loc[mask_pos, 'pnl_pct'] = (
(net_sell_price[mask_pos] - portfolio_df.loc[mask_pos, 'entry_price'])
/ portfolio_df.loc[mask_pos, 'entry_price'] * 100
)
st.dataframe(portfolio_df[['ticker', 'entry_date', 'Lot', 'shares', 'entry_price', 'current_price', 'unrealized_pnl', 'pnl_pct']], use_container_width=True)
total_pnl = portfolio_df['unrealized_pnl'].sum()
st.metric("Total Unrealized P&L (Net Fee BEI)", f"Rp {total_pnl:,.2f}", delta=f"{total_pnl:+,.2f}")
col_hapus, col_exp, _ = st.columns([1, 1, 1])
with col_hapus:
if st.button("Hapus Semua Posisi", use_container_width=True):
st.session_state.portfolio = []
save_local_portfolio([])
st.rerun()
with col_exp:
csv_data = pd.DataFrame(st.session_state.portfolio).to_csv(index=False).encode('utf-8')
st.download_button(
label="💾 Ekspor Portfolio (CSV)",
data=csv_data,
file_name=f"portfolio_{date.today()}.csv",
mime="text/csv",
use_container_width=True
)
with st.expander("🗑️ Hapus Posisi Tertentu"):
for idx, pos in enumerate(list(st.session_state.portfolio)):
col_a, col_b = st.columns([4, 1])
with col_a:
st.write(f"{pos['ticker']} — {int(pos['shares'])//100} Lot @ Rp {float(pos['entry_price']):,.2f}")
with col_b:
if st.button("Hapus", key=f"del_pos_{pos['ticker']}_{idx}"):
st.session_state.portfolio.pop(idx)
save_local_portfolio(st.session_state.portfolio)
st.rerun()
else:
st.info("Belum ada posisi. Gunakan form di atas untuk menambahkan.")
uploaded_port = st.file_uploader("📂 Muat Portfolio dari CSV", type=["csv"], key="portfolio_upload")
if uploaded_port is not None:
try:
loaded_df = pd.read_csv(uploaded_port)
required_cols = {'ticker', 'entry_date', 'entry_price', 'shares'}
if required_cols.issubset(loaded_df.columns):
st.session_state.portfolio = loaded_df[list(required_cols)].to_dict('records')
save_local_portfolio(st.session_state.portfolio)
st.success("Portfolio berhasil dimuat!")
st.rerun()
else:
st.error("Format CSV tidak sesuai. Kolom wajib: ticker, entry_date, entry_price, shares.")
except Exception as e:
st.error(f"Gagal membaca CSV: {e}")
st.divider()
st.subheader("📊 Portfolio Optimizer (Markowitz)")
if not SCIPY_AVAILABLE:
st.warning("Library 'scipy' tidak tersedia.")
else:
optimizer_mode = st.radio("Pilih aset untuk optimasi:",
("Gunakan saham dari portfolio", "Pilih saham sendiri"),
horizontal=True)
if optimizer_mode == "Gunakan saham dari portfolio":
tickers_opt = list(set([p['ticker'] for p in st.session_state.portfolio])) if st.session_state.portfolio else []
else:
tickers_input = st.text_input("Masukkan ticker (pisahkan koma)", value=",".join(IHSG_BLUE_CHIPS[:5]))
tickers_opt = [fix_ticker(t.strip()) for t in tickers_input.split(",") if t.strip()]
if len(tickers_opt) >= 2:
period_opt = st.selectbox("Periode data untuk optimasi", ["1y", "2y", "6mo"], index=0)
with st.spinner("Menghitung optimasi portofolio..."):
returns_opt = get_portfolio_returns(tuple(tickers_opt), period=period_opt)
if returns_opt.empty or len(returns_opt.columns) < 2:
st.error("Data tidak cukup untuk optimasi.")
else:
opt_tickers = returns_opt.columns.tolist()
opt_weights = optimize_portfolio(returns_opt)
opt_return, opt_vol, opt_sharpe = portfolio_statistics(opt_weights, returns_opt, returns_opt.cov())
col1, col2, col3 = st.columns(3)
col1.metric("Expected Annual Return", f"{opt_return100:.2f}%")
col2.metric("Expected Volatility", f"{opt_vol100:.2f}%")
col3.metric("Sharpe Ratio", f"{opt_sharpe:.3f}")
weights_df = pd.DataFrame({
"Saham": opt_tickers,
"Bobot Optimal": opt_weights,
"Bobot (%)": [f"{w*100:.1f}%" for w in opt_weights]
}).sort_values("Bobot Optimal", ascending=False)
st.dataframe(weights_df, use_container_width=True)
else:
st.info("Pilih minimal 2 saham untuk optimasi.")

========== TAB 5: BACKTEST ==========

with tab5:
st.header("🧪 Backtesting Strategi (Fraksi BEI)")
col1, col2, col3 = st.columns(3)
with col1:
rsi_buy = st.slider("RSI Buy Threshold", 20, 45, 35, 1)
with col2:
rsi_sell = st.slider("RSI Sell Threshold", 60, 85, 70, 1)
with col3:
sma_period = st.slider("SMA Period", 10, 50, 20, 5)
commission = st.checkbox("Include Fee Broker BEI (0.15% Beli / 0.25% Jual)", value=True)
b_comm = 0.0015 if commission else 0.0
s_comm = 0.0025 if commission else 0.0
with st.spinner("Menjalankan backtest..."):
bt_result = backtest_strategy(data, ticker=ticker, rsi_buy=rsi_buy, rsi_sell=rsi_sell,
sma_period=sma_period, buy_comm=b_comm, sell_comm=s_comm)
if bt_result:
col_ret, col_trades, col_bh, col_sh = st.columns(4)
col_ret.metric("Total Return", f"{bt_result['total_return']:.2f}%")
col_trades.metric("Jumlah Transaksi", bt_result['num_trades'])
col_bh.metric("Buy & Hold Return", f"{bt_result['bh_return']:.2f}%")
col_sh.metric("Sharpe Ratio", f"{bt_result['sharpe']:.2f}")
col_mdd, col_pf, col_wr = st.columns(3)
col_mdd.metric("Max Drawdown (MDD)", f"{bt_result['mdd']:.2f}%")
pf_val = bt_result['profit_factor']
col_pf.metric("Profit Factor", "∞" if pf_val == float('inf') else f"{pf_val:.2f}")
col_wr.metric("Win Rate", f"{bt_result['win_rate']:.1f}%")
st.write(f"Modal Akhir: Rp {bt_result['final_capital']:,.2f}")
if len(bt_result['equity_curve']) > 0:
equity_df = pd.DataFrame({'Date': bt_result['equity_dates'], 'Equity': bt_result['equity_curve']})
fig_eq = go.Figure()
fig_eq.add_trace(go.Scatter(x=equity_df['Date'], y=equity_df['Equity'], mode='lines', name='Equity'))
fig_eq.update_layout(title="Pertumbuhan Modal (Simulasi Fraksi BEI)", xaxis_title="Tanggal", yaxis_title="Nilai (Rp)", height=380)
st.plotly_chart(fig_eq, use_container_width=True, config={'displayModeBar': False})
with st.expander("Lihat Detail Transaksi"):
if bt_result['trades']:
st.dataframe(pd.DataFrame(bt_result['trades'], columns=['Tipe', 'Tanggal', 'Harga Eksekusi']))
else:
st.info("Tidak ada transaksi.")
else:
st.warning(f"Data tidak cukup untuk backtest (minimal 50 baris, saat ini {len(data)} baris).")

========== TAB 6: INFO ==========

with tab6:
if not ticker.startswith('^') and fund_summary:
st.subheader("📊 Fundamental Details")
div_yield_val = fund_summary.get('DivYield')
div_str = f"{div_yield_val:.2f}%" if (div_yield_val is not None and pd.notna(div_yield_val)) else "N/A"
col1, col2 = st.columns(2)
with col1:
st.metric("PER (TTM)", f"{fund_summary['PER']:.2f}" if pd.notna(fund_summary.get('PER')) else "N/A")
st.metric("PBV", f"{fund_summary['PBV']:.2f}" if pd.notna(fund_summary.get('PBV')) else "N/A")
st.metric("Dividend Yield", div_str)
st.metric("Market Cap", f"Rp {fund_summary['MarketCap']/1e12:.2f} T" if pd.notna(fund_summary.get('MarketCap')) else "N/A")
st.metric("Sektor", fund_summary.get('sector') or "N/A")
with col2:
st.metric("ROA", f"{fund_summary['roa']*100:.2f}%" if pd.notna(fund_summary.get('roa')) else "N/A")
st.metric("ROE", f"{fund_summary['ROE']:.2f}%" if pd.notna(fund_summary.get('ROE')) else "N/A")
st.metric("Debt to Equity", f"{fund_summary['debt_to_equity']:.2f}" if pd.notna(fund_summary.get('debt_to_equity')) else "N/A")
st.metric("Profit Margin", f"{fund_summary['profit_margin']*100:.2f}%" if pd.notna(fund_summary.get('profit_margin')) else "N/A")
st.metric("Revenue Growth (YoY)", f"{fund_summary['revenue_growth']*100:.2f}%" if pd.notna(fund_summary.get('revenue_growth')) else "N/A")
else:
st.info("Data fundamental tidak tersedia untuk ticker ini.")

========== TAB 7: SMART MONEY ==========

with tab7:
st.header("🏦 Smart Money / Bandarmology Proxy")
sm_res = analyze_smart_money(data)
st.metric("Smart Money Score", f"{sm_res['raw_score']}/4")
st.metric("Status", sm_res['status'])
if sm_res['status'] == "Accumulation":
st.success("💰 Smart Money sedang mengakumulasi (tekanan beli).")
elif sm_res['status'] == "Distribution":
st.error("⚠️ Smart Money mendistribusikan (tekanan jual).")
elif sm_res['status'] == "Data Tidak Cukup":
st.warning("⚠️ Data historis kurang (<20 baris).")
else:
st.info("Netral, belum ada sinyal kuat.")
if sm_res['status'] != "Data Tidak Cukup":
st.subheader("Komponen Score")
st.write(f"✅ CMF > 0: {sm_res['cmf_ok']}")
st.write(f"✅ AD Naik (5 hari): {sm_res['ad_ok']}")
st.write(f"✅ Volume Spike (>1.5x MA): {sm_res['vol_ok']}")
st.write(f"✅ Harga > SMA20: {sm_res['price_ok']}")

========== TAB 8: MACRO MARKET ==========

with tab8:
st.header("🌍 Macro Market Dashboard")
macro_status, macro_score = get_macro_signal()
st.metric("Macro Condition", macro_status)
st.metric("Macro Score", f"{macro_score}/3")
try:
ihsg, usd, nasdaq = get_macro_data_async()
col1, col2, col3 = st.columns(3)
col1.metric("IHSG", f"{safe_last(ihsg):.2f}" if len(ihsg) > 0 else "N/A",
f"{((safe_last(ihsg)/ihsg.iloc[0])-1)*100:.2f}%" if len(ihsg) > 0 and ihsg.iloc[0] != 0 else None)
col2.metric("USD/IDR", f"{safe_last(usd):.2f}" if len(usd) > 0 else "N/A",
f"{((safe_last(usd)/usd.iloc[0])-1)*100:.2f}%" if len(usd) > 0 and usd.iloc[0] != 0 else None)
col3.metric("Nasdaq", f"{safe_last(nasdaq):.2f}" if len(nasdaq) > 0 else "N/A",
f"{((safe_last(nasdaq)/nasdaq.iloc[0])-1)*100:.2f}%" if len(nasdaq) > 0 and nasdaq.iloc[0] != 0 else None)
except Exception:
st.info("Tidak dapat mengambil data makro saat ini.")

========== TAB 9: SECTOR FLOW ==========

with tab9:
st.header("🔄 Sector Rotation (5 Hari Terakhir)")
best, sector_data = get_sector_rotation()
st.metric("Leading Sector", best)
if sector_data:
df_sector = pd.DataFrame(list(sector_data.items()), columns=["Sektor", "Return 5 Hari"]).sort_values("Return 5 Hari", ascending=False)
st.bar_chart(df_sector.set_index("Sektor"))
else:
st.info("Tidak dapat mengambil data sektor.")

========== FOOTER ==========

st.markdown("---")
st.caption("⚠️ DISCLAIMER: Dashboard ini hanya untuk edukasi dan analisis otomatis. Bukan rekomendasi beli/jual.")
gc.collect()
