import os
import re
import time
import warnings
import argparse
import webbrowser
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import yfinance as yf
import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from rich.console import Console
from rich.panel import Panel
from rich import box

warnings.filterwarnings("ignore")
console = Console()
sia = SentimentIntensityAnalyzer()

# ==========================================
# 1. NEWS & SENTIMENT ENGINE (CACHE-BUSTED)
# ==========================================
NATIONAL_FEEDS = [
    ("Business Recorder", "https://www.brecorder.com/feeds/latest-news"),
    ("Dawn Business", "https://www.dawn.com/feeds/business"),
    ("Profit PK", "https://profit.pakistantoday.com.pk/feed/"),
]

GLOBAL_FEEDS = [
    ("Yahoo Finance Global", "https://finance.yahoo.com/news/rssindex"),
    ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
]

PSX_MACRO_KEYWORDS = [
    "psx", "kse", "stock", "share", "equity", "market", "sbp", "state bank",
    "interest rate", "policy rate", "monetary", "inflation", "cpi", "imf",
    "rupee", "pkr", "usd", "dollar", "t-bill", "sukuk", "dividend", "profit",
    "earnings", "quarter", "bank", "cement", "oil", "gas", "power", "fertilizer",
    "fuel", "energy", "tax", "fbr", "budget", "economy", "economic", "export",
    "import", "circular debt", "tariff", "fed", "crude", "brent", "gold"
]

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}

def fetch_rss_sentiment(feeds, keyword_filter=None, max_items=6):
    scores, headlines = [], []
    ts = int(time.time())
    for source, url in feeds:
        try:
            sep = "&" if "?" in url else "?"
            resp = requests.get(f"{url}{sep}_ts={ts}", headers=HTTP_HEADERS, timeout=8)
            resp.raise_for_status()
            feed = feedparser.parse(resp.text)
            count = 0
            for entry in feed.entries:
                title = (entry.get("title") or "").strip()
                if not title:
                    continue
                if keyword_filter and not any(k.lower() in title.lower() for k in keyword_filter):
                    continue
                compound = sia.polarity_scores(title)["compound"]
                scores.append(compound)
                headlines.append((source, title, compound))
                count += 1
                if count >= max_items:
                    break
        except Exception:
            continue
    avg_score = float(np.mean(scores)) if scores else 0.0
    return avg_score, headlines

def analyze_news(ticker_clean, is_psx=True, yf_symbol=None):
    sym = yf_symbol or (f"{ticker_clean}.KA" if is_psx else ticker_clean)
    stock_scores, stock_headlines = [], []
    try:
        sess = requests.Session()
        sess.headers.update(HTTP_HEADERS)
        raw_news = yf.Ticker(sym, session=sess).news or []
        for item in raw_news[:8]:
            title = (item.get("content", {}).get("title") or item.get("title") or "").strip()
            if title:
                c = sia.polarity_scores(title)["compound"]
                stock_scores.append(c)
                stock_headlines.append(("Yahoo/Stock", title, c))
    except Exception:
        pass

    stock_avg = float(np.mean(stock_scores)) if stock_scores else 0.0
    nat_keywords = PSX_MACRO_KEYWORDS + [ticker_clean.lower()]
    nat_avg, nat_headlines = fetch_rss_sentiment(NATIONAL_FEEDS, keyword_filter=nat_keywords, max_items=5)
    glob_avg, glob_headlines = fetch_rss_sentiment(GLOBAL_FEEDS, keyword_filter=PSX_MACRO_KEYWORDS, max_items=5)

    combined = (stock_avg * 0.45) + (nat_avg * 0.35) + (glob_avg * 0.20)
    return {
        "combined": combined,
        "stock_avg": stock_avg,
        "nat_avg": nat_avg,
        "glob_avg": glob_avg,
        "headlines": (stock_headlines[:4] + nat_headlines[:5] + glob_headlines[:4])
    }

# ==========================================
# 2. SYMBOL RESOLUTION & MULTI-SOURCE DATA
# ==========================================
US_TICKERS = {"NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMD", "INTC", "NFLX"}
CRYPTO_MAP = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "BNB": "BNB-USD", "XRP": "XRP-USD"}

def resolve_symbol(ticker_input, market):
    clean = ticker_input.upper().replace(".KA", "").strip()
    if clean in CRYPTO_MAP:
        return clean, CRYPTO_MAP[clean], "USD", False
    if market.upper() == "US" or clean in US_TICKERS:
        return clean, clean, "USD", False
    return clean, f"{clean}.KA", "PKR", True

def fetch_psx_dps_quote(ticker_clean):
    try:
        r_json = requests.get(
            f"https://dps.psx.com.pk/stats/{ticker_clean}?_ts={int(time.time())}",
            headers=HTTP_HEADERS,
            timeout=8,
        )
        if r_json.ok:
            data = r_json.json()
            if isinstance(data, dict):
                for key in ("PRICE", "price", "last", "close", "ldcp"):
                    if key in data and data[key] is not None:
                        val = float(str(data[key]).replace(",", ""))
                        if val > 0:
                            return val, "PSX_DPS_JSON"
    except Exception:
        pass

    try:
        r_html = requests.get(
            f"https://dps.psx.com.pk/company/{ticker_clean}?_ts={int(time.time())}",
            headers=HTTP_HEADERS,
            timeout=8,
        )
        r_html.raise_for_status()
        text = re.sub(r"<[^>]+>", " ", r_html.text)
        m = re.search(r"(?:Rs\.?|PKR)\s*([0-9]{1,5}(?:\.[0-9]{1,2})?)", text)
        if m:
            val = float(m.group(1))
            if val > 0:
                return val, "PSX_DPS_HTML"
    except Exception:
        pass

    return None, "N/A"

def fetch_price_history(ticker_clean, yf_symbol, is_psx=True, live_price=None, max_drift=0.35):
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    t_obj = yf.Ticker(yf_symbol, session=session)

    df = t_obj.history(period="1y", interval="1d", auto_adjust=False)
    if df.empty:
        df = yf.download(
            yf_symbol, period="1y", interval="1d",
            auto_adjust=False, progress=False, threads=False
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    bar_close = float(df["Close"].iloc[-1]) if not df.empty else None
    last_bar_str = str(df.index[-1].date()) if (not df.empty and hasattr(df.index[-1], "date")) else "N/A"
    today_str = datetime.now().strftime("%Y-%m-%d")
    is_stale_bar = (last_bar_str != "N/A" and last_bar_str < today_str)

    latest_quote = None
    quote_status = "N/A"

    if is_psx:
        dps_val, dps_src = fetch_psx_dps_quote(ticker_clean)
        if dps_val is not None:
            if bar_close is None or abs(dps_val - bar_close) / max(bar_close, 1e-6) <= max_drift:
                latest_quote = dps_val
                quote_status = dps_src
            else:
                quote_status = f"DPS_DRIFT({dps_val:.2f})"

    if latest_quote is None:
        try:
            fast = getattr(t_obj, "fast_info", None)
            if fast:
                lp = fast.get("lastPrice") or getattr(fast, "last_price", None)
                if lp and float(lp) > 0:
                    cand = float(lp)
                    if bar_close is None or abs(cand - bar_close) / max(bar_close, 1e-6) <= max_drift:
                        latest_quote = cand
                        quote_status = "YF_FAST"
                    else:
                        quote_status = f"REJECTED_MISMATCH({cand:.2f})"
        except Exception:
            pass

    price_source = "BAR_CLOSE"
    if not df.empty:
        df = df.copy()
        if live_price is not None and live_price > 0:
            val = float(live_price)
            if is_stale_bar:
                new_idx = pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))
                prev_row = df.iloc[-1].copy()
                prev_row["Open"] = val
                prev_row["High"] = max(val, float(prev_row["High"]))
                prev_row["Low"] = min(val, float(prev_row["Low"]))
                prev_row["Close"] = val
                df.loc[new_idx] = prev_row
                last_bar_str = str(new_idx.date())
                is_stale_bar = False
            else:
                df.iloc[-1, df.columns.get_loc("Close")] = val
                df.iloc[-1, df.columns.get_loc("High")] = max(val, float(df["High"].iloc[-1]))
                df.iloc[-1, df.columns.get_loc("Low")] = min(val, float(df["Low"].iloc[-1]))
            latest_quote = val
            quote_status = "MANUAL_OVERRIDE"
            price_source = "MANUAL_OVERRIDE"
        elif latest_quote is not None and quote_status in ("PSX_DPS_JSON", "PSX_DPS_HTML", "YF_FAST"):
            if is_stale_bar:
                new_idx = pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))
                prev_row = df.iloc[-1].copy()
                prev_row["Open"] = latest_quote
                prev_row["High"] = max(latest_quote, float(prev_row["High"]))
                prev_row["Low"] = min(latest_quote, float(prev_row["Low"]))
                prev_row["Close"] = latest_quote
                df.loc[new_idx] = prev_row
                last_bar_str = str(new_idx.date())
                is_stale_bar = False
            else:
                df.iloc[-1, df.columns.get_loc("Close")] = latest_quote
                df.iloc[-1, df.columns.get_loc("High")] = max(latest_quote, float(df["High"].iloc[-1]))
                df.iloc[-1, df.columns.get_loc("Low")] = min(latest_quote, float(df["Low"].iloc[-1]))
            price_source = quote_status

    return t_obj, df, last_bar_str, is_stale_bar, latest_quote, quote_status, price_source

# ==========================================
# 3. TECHNICAL INDICATORS & CHART STRUCTURE
# ==========================================
def compute_indicators(df):
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    df["EMA9"] = close.ewm(span=9, adjust=False).mean()
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    sma20 = close.rolling(window=20).mean()
    std20 = close.rolling(window=20).std()
    df["BB_Upper"] = sma20 + (std20 * 2)
    df["BB_Lower"] = sma20 - (std20 * 2)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()

    df["Vol_SMA20"] = volume.rolling(window=20).mean()
    df["Vol_Ratio"] = volume / df["Vol_SMA20"].replace(0, np.nan)
    return df

def find_support_resistance(df, lookback=60):
    recent = df.tail(lookback)
    highs = recent["High"].values
    lows = recent["Low"].values

    pivot_highs, pivot_lows = [], []
    for i in range(2, len(recent) - 2):
        if highs[i] == max(highs[i-2:i+3]):
            pivot_highs.append(float(highs[i]))
        if lows[i] == min(lows[i-2:i+3]):
            pivot_lows.append(float(lows[i]))

    current = float(recent["Close"].iloc[-1])
    supports = sorted([l for l in pivot_lows if l < current], reverse=True)
    resistances = sorted([h for h in pivot_highs if h > current])

    s1 = supports[0] if supports else float(recent["Low"].min())
    s2 = supports[1] if len(supports) > 1 else s1 * 0.96
    r1 = resistances[0] if resistances else float(recent["High"].max())
    r2 = resistances[1] if len(resistances) > 1 else r1 * 1.05
    return s1, s2, r1, r2

# ==========================================
# 4. FUNDAMENTALS & PREVIOUS RESULTS
# ==========================================
def fetch_fundamentals(ticker_obj):
    info = {}
    try:
        info = ticker_obj.info or {}
    except Exception:
        pass

    fundamentals = {
        "name": info.get("longName", info.get("shortName", "N/A")),
        "sector": info.get("sector", "N/A"),
        "pe": info.get("trailingPE"),
        "fwd_pe": info.get("forwardPE"),
        "pb": info.get("priceToBook"),
        "div_yield": info.get("dividendYield"),
        "de": info.get("debtToEquity"),
        "margin": info.get("profitMargins"),
        "rev_growth": info.get("revenueGrowth"),
        "earn_growth": info.get("earningsGrowth"),
        "high_52w": info.get("fiftyTwoWeekHigh"),
        "low_52w": info.get("fiftyTwoWeekLow"),
    }

    earnings_summary = "No recent quarterly data found."
    try:
        ed = ticker_obj.earnings_dates
        if ed is not None and not ed.empty:
            past = ed[ed["Reported EPS"].notna()].head(3)
            if not past.empty:
                lines = []
                for idx, row in past.iterrows():
                    dt_str = str(idx.date()) if hasattr(idx, "date") else str(idx)[:10]
                    est = row.get("EPS Estimate", "N/A")
                    rep = row.get("Reported EPS", "N/A")
                    surp = row.get("Surprise(%)", "N/A")
                    lines.append(f"{dt_str}: Rep {rep} vs Est {est} (Surp: {surp}%)")
                earnings_summary = " | ".join(lines)
    except Exception:
        pass

    fundamentals["earnings"] = earnings_summary
    return fundamentals

# ==========================================
# 5. SCORING MODEL, TRADE LEVELS & OPINION
# ==========================================
def score_and_plan(df, s1, s2, r1, r2, fund, news, is_stale_bar=False):
    last = df.iloc[-1]
    prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else float(last["Close"])
    price = float(last["Close"])
    atr = float(last["ATR"])
    rsi = float(last["RSI"])
    vol_ratio = float(last["Vol_Ratio"]) if not np.isnan(last["Vol_Ratio"]) else 1.0
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    ema200 = float(last["EMA200"])
    macd_hist = float(last["MACD_Hist"])

    day_chg_pct = ((price - prev_close) / max(prev_close, 1e-6)) * 100.0
    at_upper_cap = day_chg_pct >= 9.5

    tech_score = 25.0
    reasons = []

    if price > ema20:
        tech_score += 5
        reasons.append("Price above EMA20 (short-term uptrend)")
    else:
        tech_score -= 5
        reasons.append("Price below EMA20 (short-term weakness)")

    if float(last["EMA9"]) > ema20:
        tech_score += 4
    if price > ema50:
        tech_score += 4
    if price > ema200:
        tech_score += 3
        reasons.append("Above EMA200 (macro bullish)")

    if 30 <= rsi <= 45:
        tech_score += 6
        reasons.append(f"RSI {rsi:.1f} near oversold bounce zone")
    elif rsi < 30:
        tech_score += 4
        reasons.append(f"RSI {rsi:.1f} deeply oversold (watch reversal)")
    elif rsi > 70:
        tech_score -= 8
        reasons.append(f"RSI {rsi:.1f} overbought (pullback risk)")

    if macd_hist > 0 and float(last["MACD"]) > float(last["MACD_Signal"]):
        tech_score += 5
        reasons.append("MACD bullish crossover")
    elif macd_hist < 0:
        tech_score -= 4
        reasons.append("MACD histogram negative (momentum cooling)")

    if vol_ratio >= 1.5 and price > prev_close:
        tech_score += 5
        reasons.append(f"Strong buying volume ({vol_ratio:.2f}x 20-day avg)")
    elif vol_ratio >= 1.5 and price < prev_close:
        tech_score -= 5
        reasons.append(f"Heavy selling volume ({vol_ratio:.2f}x 20-day avg)")

    if at_upper_cap:
        reasons.append(f"Session surge +{day_chg_pct:.1f}% (near/at PSX upper lock — chase risk)")

    tech_score = max(0, min(50, tech_score))

    fund_score = 15.0
    if fund["pe"] is not None:
        if 0 < fund["pe"] < 12:
            fund_score += 6
            reasons.append(f"Low P/E ({fund['pe']:.1f})")
        elif fund["pe"] > 25:
            fund_score -= 4
    if fund["div_yield"] is not None and fund["div_yield"] > 0.05:
        fund_score += 3
        reasons.append(f"High Dividend Yield ({fund['div_yield']*100:.1f}%)")
    if fund["earn_growth"] is not None:
        if fund["earn_growth"] > 0.10:
            fund_score += 4
            reasons.append(f"Positive Earnings Growth ({fund['earn_growth']*100:.1f}%)")
        elif fund["earn_growth"] < -0.10:
            fund_score -= 4
    if fund["margin"] is not None and fund["margin"] > 0.12:
        fund_score += 2
    fund_score = max(0, min(30, fund_score))

    news_score = max(0, min(20, 10.0 + (news["combined"] * 10.0)))
    total_score = tech_score + fund_score + news_score

    if total_score >= 68:
        verdict, color, badge_bg = "STRONG BUY SETUP", "bold green", "#16a34a"
    elif total_score >= 56:
        verdict, color, badge_bg = "ACCUMULATE / BUY DIP", "green", "#22c55e"
    elif total_score >= 45:
        verdict, color, badge_bg = "HOLD / WAIT FOR CONFIRMATION", "yellow", "#ca8a04"
    else:
        verdict, color, badge_bg = "AVOID / BEARISH", "bold red", "#dc2626"

    if at_upper_cap:
        buy_low = max(prev_close, price - 0.8 * atr)
        buy_high = price
    elif (price - s1) / max(price, 1e-6) < 0.008:
        buy_low = min(s2, price - 0.8 * atr) if s2 < price else price - 0.8 * atr
        buy_high = price
    else:
        buy_low = max(s1, price - 0.8 * atr)
        buy_high = price

    stop_loss = min(buy_low - 1.2 * atr, s2 - 0.5 * atr)
    if stop_loss >= buy_low:
        stop_loss = buy_low * 0.96

    risk_per_share = max(0.01, buy_low - stop_loss)
    tp1 = max(r1, buy_high + 1.5 * risk_per_share)
    tp2 = max(r2, buy_high + 2.5 * risk_per_share)

    rr_tp1 = (tp1 - buy_low) / risk_per_share
    rr_tp2 = (tp2 - buy_low) / risk_per_share
    risk_pct_move = (risk_per_share / max(buy_low, 1e-6)) * 100.0
    tp1_pct_move = ((tp1 - buy_low) / max(buy_low, 1e-6)) * 100.0
    tp2_pct_move = ((tp2 - buy_low) / max(buy_low, 1e-6)) * 100.0

    trend_txt = "bullish above its 20-day and 50-day EMAs" if (price > ema20 and price > ema50) else (
        "holding above its 20-day EMA" if price > ema20 else "trading below its short-term 20-day EMA"
    )
    mom_txt = "momentum is strengthening" if macd_hist > 0 else "momentum is still cooling (negative MACD histogram)"
    vol_txt = f"backed by elevated volume ({vol_ratio:.2f}x avg)" if vol_ratio >= 1.3 else f"on muted volume ({vol_ratio:.2f}x avg)"
    news_txt = "supportive" if news["combined"] > 0.1 else ("cautious/negative" if news["combined"] < -0.1 else "broadly neutral")

    if at_upper_cap:
        action_txt = f"Stock just jumped +{day_chg_pct:.1f}% toward upper cap; avoid chasing at {price:.2f} and wait for a retest of {buy_low:.2f}–{prev_close:.2f}."
    elif total_score >= 68:
        action_txt = f"Short-term long bias inside {buy_low:.2f}–{buy_high:.2f}, invalidation below {stop_loss:.2f}."
    elif total_score >= 56:
        action_txt = f"Favor dip entries near {buy_low:.2f}; watch for a break above R1 ({r1:.2f}) toward TP1 ({tp1:.2f})."
    elif total_score >= 45:
        action_txt = f"Mixed setup; wait for a reclaim above {ema20:.2f} (EMA20) or a pullback test near {s2:.2f} (S2)."
    else:
        action_txt = f"Avoid fresh longs until price reclaims {s1:.2f} with improving volume."

    stale_note = " Note: daily bar still lags today's date." if is_stale_bar else ""
    opinion = (
        f"Technically, the stock is {trend_txt}, {vol_txt}, while {mom_txt} (RSI {rsi:.1f}). "
        f"Filtered news sentiment is {news_txt} ({news_score:.1f}/20). {action_txt}{stale_note}"
    )

    return {
        "price": price,
        "tech_score": tech_score,
        "fund_score": fund_score,
        "news_score": news_score,
        "total_score": total_score,
        "verdict": verdict,
        "color": color,
        "badge_bg": badge_bg,
        "buy_low": buy_low,
        "buy_high": buy_high,
        "stop_loss": stop_loss,
        "tp1": tp1,
        "tp2": tp2,
        "rr_tp1": rr_tp1,
        "rr_tp2": rr_tp2,
        "risk_pct_move": risk_pct_move,
        "tp1_pct_move": tp1_pct_move,
        "tp2_pct_move": tp2_pct_move,
        "reasons": reasons,
        "opinion": opinion,
        "atr": atr,
        "rsi": rsi,
        "vol_ratio": vol_ratio,
        "ema20": ema20,
        "ema50": ema50,
        "macd_hist": macd_hist,
        "s1": s1, "s2": s2, "r1": r1, "r2": r2
    }

# ==========================================
# 6. HTML REPORT GENERATOR
# ==========================================
def save_html_report(clean, currency, yf_symbol, last_bar_str, is_stale_bar, latest_quote, quote_status, price_source, fund, news, plan, open_browser=False):
    os.makedirs("reports", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H%M")
    filepath = os.path.abspath(f"reports/{clean}_{ts}.html")

    pe_str = f"{fund['pe']:.2f}" if fund['pe'] else "N/A"
    pb_str = f"{fund['pb']:.2f}" if fund['pb'] else "N/A"
    div_str = f"{fund['div_yield']*100:.2f}%" if fund['div_yield'] else "N/A"
    eg_str = f"{fund['earn_growth']*100:.1f}%" if fund['earn_growth'] else "N/A"
    de_str = f"{fund['de']:.1f}" if fund['de'] else "N/A"

    quote_txt = f"{latest_quote:.2f} {currency} ({quote_status})" if latest_quote is not None else f"N/A ({quote_status})"
    stale_banner = (
        f"<div class='warn'>Data Freshness Notice: Latest chart bar is <b>{last_bar_str}</b> (behind today's date). "
        f"Price source: <b>{price_source}</b>. Pass <code>--price 71.73</code> to force today's PSX close.</div>"
        if is_stale_bar else ""
    )

    reasons_html = "".join(f"<li>{r}</li>" for r in plan["reasons"]) or "<li>No strong signals detected.</li>"
    news_rows = "".join(
        f"<tr><td class='src'>{src}</td><td>{title}</td><td class='{'pos' if sc > 0.05 else ('neg' if sc < -0.05 else 'neu')}'>{sc:+.2f}</td></tr>"
        for src, title, sc in news["headlines"]
    ) or "<tr><td colspan='3' style='color:#94a3b8;'>No matching market/ticker headlines found.</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{clean} — Swing Trade Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 28px; }}
  .container {{ max-width: 960px; margin: 0 auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: center; background: #1e293b; padding: 22px 26px; border-radius: 12px; border: 1px solid #334155; }}
  .title h1 {{ margin: 0; font-size: 26px; color: #f8fafc; }}
  .title p {{ margin: 4px 0 0; color: #94a3b8; font-size: 13px; }}
  .badge {{ background: {plan['badge_bg']}; color: #fff; padding: 8px 16px; border-radius: 999px; font-weight: 700; font-size: 13px; }}
  .warn {{ background: #422006; color: #fde68a; border: 1px solid #ca8a04; padding: 12px 16px; border-radius: 10px; margin-top: 14px; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 18px 0; }}
  .kpi {{ background: #1e293b; padding: 16px; border-radius: 10px; border: 1px solid #334155; }}
  .kpi .label {{ font-size: 11px; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.6px; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 6px; color: #f8fafc; }}
  .card {{ background: #1e293b; padding: 20px 22px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 14px; font-size: 16px; color: #38bdf8; }}
  .opinion {{ border-left: 4px solid {plan['badge_bg']}; background: #172033; line-height: 1.6; font-size: 14.5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #334155; }}
  th {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
  .pos {{ color: #4ade80; font-weight: 600; }}
  .neg {{ color: #f87171; font-weight: 600; }}
  .neu {{ color: #facc15; font-weight: 600; }}
  .src {{ color: #38bdf8; white-space: nowrap; font-size: 12px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  ul {{ margin: 0; padding-left: 18px; line-height: 1.7; }}
  .footer {{ text-align: center; color: #64748b; font-size: 12px; margin-top: 12px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="title">
      <h1>{clean} — {fund['name']}</h1>
      <p>Symbol: {yf_symbol} &nbsp;|&nbsp; Sector: {fund['sector']} &nbsp;|&nbsp; Bar Date: {last_bar_str} &nbsp;|&nbsp; Quote: {quote_txt} &nbsp;|&nbsp; Source: {price_source}</p>
    </div>
    <div class="badge">{plan['verdict']}</div>
  </div>
  {stale_banner}

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Active Price</div><div class="val">{plan['price']:.2f} {currency}</div></div>
    <div class="kpi"><div class="label">Composite Score</div><div class="val">{plan['total_score']:.1f} / 100</div></div>
    <div class="kpi"><div class="label">Tech / Fund / News</div><div class="val" style="font-size:17px;">{plan['tech_score']:.0f} / {plan['fund_score']:.0f} / {plan['news_score']:.0f}</div></div>
    <div class="kpi"><div class="label">Risk / Reward (TP1)</div><div class="val">1:{plan['rr_tp1']:.2f}</div></div>
  </div>

  <div class="card opinion">
    <h2>Analyst Opinion</h2>
    <p style="margin:0;">{plan['opinion']}</p>
  </div>

  <div class="card">
    <h2>Actionable Trade Plan</h2>
    <table>
      <tr><th>Metric</th><th>Value</th><th>Notes</th></tr>
      <tr><td><b>Buy / Entry Zone</b></td><td>{plan['buy_low']:.2f} – {plan['buy_high']:.2f} {currency}</td><td>Scale in toward lower end of zone</td></tr>
      <tr><td><b>Stop-Loss</b></td><td class="neg">{plan['stop_loss']:.2f} {currency} (-{plan['risk_pct_move']:.1f}%)</td><td>Below S2 ({plan['s2']:.2f}) / ATR buffer</td></tr>
      <tr><td><b>Target 1 (TP1)</b></td><td class="pos">{plan['tp1']:.2f} {currency} (+{plan['tp1_pct_move']:.1f}%)</td><td>R:R = 1:{plan['rr_tp1']:.2f}</td></tr>
      <tr><td><b>Target 2 (TP2)</b></td><td class="pos">{plan['tp2']:.2f} {currency} (+{plan['tp2_pct_move']:.1f}%)</td><td>R:R = 1:{plan['rr_tp2']:.2f}</td></tr>
      <tr><td><b>Key Supports / Resistances</b></td><td colspan="2">S1: {plan['s1']:.2f} &nbsp;|&nbsp; S2: {plan['s2']:.2f} &nbsp;&nbsp;&bull;&nbsp;&nbsp; R1: {plan['r1']:.2f} &nbsp;|&nbsp; R2: {plan['r2']:.2f}</td></tr>
    </table>
  </div>

  <div class="two-col">
    <div class="card">
      <h2>Technicals</h2>
      <table>
        <tr><td>RSI (14)</td><td><b>{plan['rsi']:.1f}</b></td></tr>
        <tr><td>ATR (14)</td><td><b>{plan['atr']:.2f}</b></td></tr>
        <tr><td>Volume Ratio</td><td><b>{plan['vol_ratio']:.2f}x</b></td></tr>
        <tr><td>EMA 20 / 50</td><td><b>{plan['ema20']:.2f} / {plan['ema50']:.2f}</b></td></tr>
        <tr><td>MACD Hist</td><td><b>{plan['macd_hist']:.3f}</b></td></tr>
      </table>
    </div>
    <div class="card">
      <h2>Fundamentals</h2>
      <table>
        <tr><td>P/E Ratio</td><td><b>{pe_str}</b></td></tr>
        <tr><td>P/B Ratio</td><td><b>{pb_str}</b></td></tr>
        <tr><td>Dividend Yield</td><td><b>{div_str}</b></td></tr>
        <tr><td>Earnings Growth</td><td><b>{eg_str}</b></td></tr>
        <tr><td>Debt / Equity</td><td><b>{de_str}</b></td></tr>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Key Signals & Recent Earnings</h2>
    <ul>{reasons_html}</ul>
    <p style="margin:12px 0 0; color:#94a3b8; font-size:13px;"><b>Recent Earnings:</b> {fund['earnings']}</p>
  </div>

  <div class="card">
    <h2>Filtered News Sentiment (Stock: {news['stock_avg']:+.2f} | Nat: {news['nat_avg']:+.2f} | Glob: {news['glob_avg']:+.2f})</h2>
    <table>
      <tr><th>Source</th><th>Headline</th><th>Score</th></tr>
      {news_rows}
    </table>
  </div>
  <div class="footer">Generated {datetime.now().strftime('%Y-%m-%d %H:%M PKT')} &bull; Press <b>Ctrl + P</b> &rarr; <b>Save as PDF</b></div>
</div>
</body>
</html>"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(html)

    console.print(f"\n[bold green]HTML Report saved:[/bold green] {filepath}")
    if open_browser:
        webbrowser.open(f"file:///{filepath.replace(os.sep, '/')}")
    return filepath

# ==========================================
# 7. MAIN CLI RUNNER
# ==========================================
def run_analysis(ticker_input, market="PSX", live_price=None, no_open=False):
    clean, yf_symbol, currency, is_psx = resolve_symbol(ticker_input, market)
    console.print(f"\n[cyan]Fetching fresh data for [bold]{yf_symbol}[/bold] (Market: {'PSX' if is_psx else 'GLOBAL'})...[/cyan]")

    t_obj, df, last_bar_str, is_stale_bar, latest_quote, quote_status, price_source = fetch_price_history(
        clean, yf_symbol, is_psx=is_psx, live_price=live_price
    )
    if df.empty or len(df) < 50:
        console.print(f"[red]Error: Could not retrieve enough price history for {yf_symbol}.[/red]")
        return

    df = compute_indicators(df)
    s1, s2, r1, r2 = find_support_resistance(df)
    fund = fetch_fundamentals(t_obj)
    news = analyze_news(clean, is_psx=is_psx, yf_symbol=yf_symbol)
    plan = score_and_plan(df, s1, s2, r1, r2, fund, news, is_stale_bar=is_stale_bar)

    console.print(Panel(
        f"[bold white]{clean} — {fund['name']}[/bold white]  |  Bar: [bold cyan]{last_bar_str}[/bold cyan]  |  Source: [bold]{price_source}[/bold]\n"
        f"Price: [bold]{plan['price']:.2f} {currency}[/bold]  |  Verdict: [{plan['color']}]{plan['verdict']}[/{plan['color']}]  |  Score: [bold]{plan['total_score']:.1f}/100[/bold]\n"
        f"Buy: {plan['buy_low']:.2f}–{plan['buy_high']:.2f}  |  SL: {plan['stop_loss']:.2f} (-{plan['risk_pct_move']:.1f}%)  |  TP1: {plan['tp1']:.2f} (+{plan['tp1_pct_move']:.1f}%)  |  TP2: {plan['tp2']:.2f} (+{plan['tp2_pct_move']:.1f}%)\n"
        f"\n[bold]Opinion:[/bold] {plan['opinion']}",
        title="SHORT-TERM SWING ANALYZER",
        box=box.DOUBLE
    ))

    save_html_report(
        clean, currency, yf_symbol, last_bar_str, is_stale_bar,
        latest_quote, quote_status, price_source, fund, news, plan, open_browser=not no_open
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Short-Term Stock Swing Analyzer (PSX, US & Crypto)")
    parser.add_argument("ticker", nargs="?", help="Ticker (e.g., AKGL, MEBL, NVDA, BTC)")
    parser.add_argument("--market", default="PSX", choices=["PSX", "US"], help="Market: PSX (default) or US")
    parser.add_argument("--price", type=float, default=None, help="Override latest bar price for current-session levels")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the HTML report in browser")
    args = parser.parse_args()

    if not args.ticker:
        t = input("Enter ticker (e.g., AKGL, MEBL, NVDA, BTC): ").strip()
        m = input("Market [PSX / US] (default PSX): ").strip() or "PSX"
        run_analysis(t, market=m, live_price=args.price, no_open=args.no_open)
    else:
        run_analysis(args.ticker, market=args.market, live_price=args.price, no_open=args.no_open)
