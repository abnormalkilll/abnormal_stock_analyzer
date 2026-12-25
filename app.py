import glob
import os
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse
from stock_analyzer import (
    analyze_news,
    compute_indicators,
    fetch_fundamentals,
    fetch_price_history,
    find_support_resistance,
    resolve_symbol,
    save_html_report,
    score_and_plan,
)

app = FastAPI(title="Stock Analyzer API")
REPORTS_DIR = os.path.abspath("reports")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Stock Report Generator</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      padding: 24px;
      max-width: 480px;
      margin: auto;
    }
    h2 { margin-top: 0; color: #f8fafc; }
    label { display: block; font-size: 13px; color: #94a3b8; margin-top: 10px; }
    input, select, button {
      width: 100%;
      box-sizing: border-box;
      padding: 12px;
      margin: 6px 0 10px;
      border-radius: 8px;
      border: 1px solid #334155;
      background: #1e293b;
      color: #f8fafc;
      font-size: 16px;
    }
    button {
      background: #0284c7;
      border: none;
      font-weight: 700;
      cursor: pointer;
    }
    button:hover { background: #0369a1; }
  </style>
</head>
<body>
  <h2>Generate Swing Report</h2>
  <form action="/generate" method="get" onsubmit="cleanEmptyFields(this)">
    <label for="ticker">Ticker</label>
    <input id="ticker" name="ticker" placeholder="AKGL, MEBL, NVDA, BTC" required>

    <label for="market">Market</label>
    <select id="market" name="market">
      <option value="PSX" selected>PSX</option>
      <option value="US">US</option>
    </select>

    <label for="price">Optional Live Price Override</label>
    <input id="price" name="price" type="text" inputmode="decimal" placeholder="Leave blank for auto quote">

    <button type="submit">Generate Report</button>
  </form>

  <script>
    function cleanEmptyFields(form) {
      for (const el of form.elements) {
        if (el.name && el.value.trim() === "") {
          el.disabled = true;
        }
      }
    }
  </script>
</body>
</html>"""


def _parse_optional_price(raw_price: str | None) -> float | None:
    if raw_price is None:
        return None
    cleaned = raw_price.strip()
    if cleaned == "":
        return None
    val = float(cleaned)
    if val <= 0:
        raise ValueError("Price must be greater than 0")
    return val


@app.get("/generate")
def generate(
    ticker: str,
    market: str = "PSX",
    price: str | None = Query(default=None),
):
    try:
        live_price = _parse_optional_price(price)
    except ValueError:
        return HTMLResponse(
            "<h3>Invalid price override. Enter a positive number or leave it blank.</h3>",
            status_code=400,
        )

    clean, yf_symbol, currency, is_psx = resolve_symbol(ticker, market)
    t_obj, df, last_bar_str, is_stale_bar, latest_quote, quote_status, price_source = fetch_price_history(
        clean, yf_symbol, is_psx=is_psx, live_price=live_price
    )
    if df.empty or len(df) < 50:
        return HTMLResponse(
            f"<h3>Not enough price history for {yf_symbol}.</h3>",
            status_code=404,
        )

    df = compute_indicators(df)
    s1, s2, r1, r2 = find_support_resistance(df)
    fund = fetch_fundamentals(t_obj)
    news = analyze_news(clean, is_psx=is_psx, yf_symbol=yf_symbol)
    plan = score_and_plan(df, s1, s2, r1, r2, fund, news, is_stale_bar=is_stale_bar)

    report_path = save_html_report(
        clean,
        currency,
        yf_symbol,
        last_bar_str,
        is_stale_bar,
        latest_quote,
        quote_status,
        price_source,
        fund,
        news,
        plan,
        open_browser=False,
    )
    return FileResponse(report_path, media_type="text/html")


@app.get("/latest/{ticker}")
def latest(ticker: str):
    clean = ticker.upper().replace(".KA", "").strip()
    matches = sorted(glob.glob(os.path.join(REPORTS_DIR, f"{clean}_*.html")))
    if not matches:
        return HTMLResponse("<h3>No report found yet.</h3>", status_code=404)
    return FileResponse(matches[-1], media_type="text/html")
