# Stock Direction Prediction — ML Trading Signal System

An end-to-end machine learning pipeline that predicts next-day stock price direction (UP/DOWN) for 9 equities using price technicals, NLP-based news sentiment, and macroeconomic features. Includes a live analyst dashboard powered by FastAPI and Streamlit.

---

## Project Overview

This project answers a practical question: *can a machine learning model trained on publicly available data generate a statistically significant trading signal?*

The system ingests daily price data and financial news from Alpha Vantage, engineers over 25 features across three categories (technical, sentiment, macro), trains three classifier models per ticker, evaluates strategy performance using institutional-grade metrics (Sharpe ratio, Jensen's Alpha), and serves live next-day predictions through a web dashboard.

**Tickers covered:** AAPL, AMD, BA, DIS, JPM, NFLX, PFE, V, WMT

---

## Architecture

```
Alpha Vantage API
      |
      v
 pipeline.py          <- Raw data ingestion (prices + news sentiment)
      |
      v
 features.py          <- Feature engineering (technicals, sentiment, macro)
      |
      v
  macro.py            <- Macroeconomic feature construction (FRED data)
      |
      v
  model.py            <- Model training + MLflow experiment tracking
      |
      v
 analyze.py           <- Strategy backtesting (Sharpe, Jensen's Alpha vs SPY)
      |
      v
  api.py              <- FastAPI backend (live predictions)
      |
      v
dashboard.py          <- Streamlit analyst dashboard
```

---

## Features

### Price Technical Features (13)
| Feature | Description |
|---|---|
| `return_1d` | 1-day price return |
| `return_3d` | 3-day price return |
| `return_5d` | 5-day price return |
| `volatility_5d` | 5-day rolling return standard deviation |
| `volume_change_1d` | 1-day volume percent change |
| `hl_spread` | (High - Low) / Close — intraday range |
| `price_to_sma5` | Price relative to 5-day moving average |
| `price_to_sma10` | Price relative to 10-day moving average |
| `price_to_sma20` | Price relative to 20-day moving average |
| `rsi_14` | 14-period Relative Strength Index |
| `macd` | MACD line (12/26 EMA difference) |
| `macd_signal` | MACD 9-period signal line |
| `macd_hist` | MACD histogram |

### News Sentiment Features (10)
Derived from Alpha Vantage News Sentiment API, aggregated daily per ticker:

| Feature | Description |
|---|---|
| `has_news` | Binary flag — news exists for this day |
| `article_count` | Number of articles |
| `avg_sentiment` | Mean ticker sentiment score |
| `median_sentiment` | Median ticker sentiment score |
| `sentiment_std` | Standard deviation of sentiment |
| `avg_relevance` | Mean article relevance score |
| `weighted_sentiment` | Relevance-weighted sentiment |
| `bullish_share` | Fraction of bullish/somewhat-bullish articles |
| `bearish_share` | Fraction of bearish/somewhat-bearish articles |
| `neutral_share` | Fraction of neutral articles |

### Macroeconomic Features (5)
Sourced from FRED via the `macro.py` pipeline:

| Feature | Description |
|---|---|
| `vix` | CBOE Volatility Index |
| `vix_ma5` | 5-day VIX moving average |
| `yield_curve` | 10Y - 2Y Treasury spread |
| `high_yield_spread` | HY corporate bond spread |
| `sp500_return_1d` | S&P 500 daily return |

**Target variable:** `target_up` — binary label, 1 if next-day close > current close, else 0.

---

## Models

Three classifiers are trained and compared for each ticker:

| Model | Key Hyperparameters | Scaling |
|---|---|---|
| Logistic Regression | `max_iter=1000` | Yes (StandardScaler) |
| Random Forest | `n_estimators=200, max_depth=6` | No |
| XGBoost | `n_estimators=200, max_depth=4, lr=0.05` | No |

**Training methodology:**
- Temporal train/test split (70% train, 30% test) — no random shuffle to prevent data leakage
- ~400 training rows, ~172 test rows per ticker (~24 months of history)
- Both pooled (all tickers combined) and per-ticker models are trained
- All experiments tracked in MLflow with metrics, parameters, and artifacts

---

## Backtesting Strategy

**Long-or-flat:** Go long when the model predicts UP, stay flat (cash) when it predicts DOWN. No short selling.

**Performance metrics:**
- **Annualized Return** — compounded strategy return scaled to 252 trading days
- **Sharpe Ratio** — annualized excess return per unit of risk (risk-free = avg Fed Funds rate over test period: 3.87%)
- **Jensen's Alpha** — OLS regression of daily excess strategy returns on daily excess SPY returns (CAPM); annualized intercept
- **Beta** — CAPM regression slope vs SPY; near-zero by construction of the long-or-flat strategy
- **vs B&H** — cumulative strategy return minus cumulative buy-and-hold return over the test window

**Market proxy:** SPY (S&P 500 ETF) — pulled via the same Alpha Vantage pipeline.

---

## Results

**Test period:** 2025-08-13 to 2026-04-20 | **Risk-free rate:** 3.87%

### Pooled Models (all 9 tickers, one model)

| Model | Ann. Return | Sharpe | Jensen's Alpha | Beta |
|---|---|---|---|---|
| Logistic Regression | +25.17% | 1.648 | +21.77% | -0.028 |
| Random Forest | +14.70% | 0.792 | +11.63% | -0.012 |
| XGBoost | +5.64% | 0.197 | +3.34% | -0.064 |
| Buy & Hold (SPY) | +16.84% | 0.993 | 0.00% | 1.000 |

### Best Model Per Ticker (selected by highest Sharpe)

| Ticker | Best Model | Ann. Return | Cum. Return | Sharpe | Alpha | vs B&H |
|---|---|---|---|---|---|---|
| AAPL | Random Forest | +19.68% | +13.05% | 0.780 | +16.26% | -1.25% |
| AMD | Logistic Regression | +59.22% | +37.36% | 1.150 | +70.43% | -16.90% |
| BA | Random Forest | -1.58% | -1.08% | -0.062 | -0.64% | +5.01% |
| DIS | Random Forest | +17.35% | +11.54% | 0.788 | +16.59% | +21.52% |
| JPM | Random Forest | +18.35% | +12.19% | 0.738 | +16.09% | +2.89% |
| NFLX | Logistic Regression | -26.50% | -18.96% | -0.872 | -25.62% | +4.18% |
| PFE | Logistic Regression | +51.12% | +32.56% | 2.335 | +47.44% | +20.25% |
| V | XGBoost | -6.13% | -4.23% | -0.461 | -8.84% | +4.93% |
| WMT | Random Forest | +33.68% | +21.91% | 1.435 | +31.83% | -7.24% |

**Key observations:**
- PFE shows the strongest risk-adjusted performance (Sharpe 2.335, Alpha +47%)
- NFLX and V generate negative alpha — the model does not generalize to all tickers, which is expected and honest
- Near-zero betas across all tickers confirm the long-or-flat strategy's market-neutral character
- The pooled logistic regression (Sharpe 1.648) outperforms SPY buy-and-hold on a risk-adjusted basis

---

## Live Dashboard

The project includes a full analyst-facing web application:

**FastAPI backend (`api.py`):**
- Trains per-ticker models on startup using historical processed data
- `GET /predict/{ticker}` — fetches live prices and news from Alpha Vantage, engineers features, runs the best model, returns prediction + confidence
- `GET /tickers` — lists all supported tickers with live performance metrics
- Automatically recomputes best model and performance metrics on every restart

**Streamlit frontend (`dashboard.py`):**
- Ticker selector with one-click prediction
- UP/DOWN signal badge with confidence score
- 30-day price history chart
- Key feature breakdown (RSI, MACD, sentiment, VIX, yield curve)
- Historical Sharpe, Alpha, and annualized return per ticker in the sidebar

---

## Setup

### Requirements
```
pandas, numpy, scikit-learn, xgboost
fastapi, uvicorn, streamlit, plotly, pydantic
mlflow, requests, matplotlib
```

Install with:
```bash
pip install pandas numpy scikit-learn xgboost fastapi uvicorn streamlit plotly pydantic mlflow requests matplotlib
```

### Environment
Create a `.env` file in the project root:
```
ALPHA_VANTAGE_API_KEY=your_key_here
```
A paid Alpha Vantage key is recommended (free tier: 25 requests/day).

### Run Order

```bash
# 1. Pull raw price and news data (full history)
python pipeline.py --ticker PFE --price-outputsize full

# 2. Build macro features
python macro.py

# 3. Engineer features
python features.py --ticker PFE

# 4. Train models (all tickers, or single ticker for demo)
python model.py
python model.py --ticker PFE

# 5. Evaluate strategy performance
python analyze.py

# 6. Launch MLflow experiment tracker
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
# Open http://localhost:5000

# 7. Start the prediction API
python -m uvicorn api:app --reload --port 8000

# 8. Launch the analyst dashboard
python -m streamlit run dashboard.py
# Open http://localhost:8501
```

---

## File Reference

| File | Purpose |
|---|---|
| `pipeline.py` | Ingests split-adjusted prices and news sentiment from Alpha Vantage; supports incremental pulls |
| `features.py` | Builds price technicals, daily sentiment aggregates, and merges macro data into a modeling table |
| `macro.py` | Fetches macroeconomic indicators from FRED (VIX, yield curve, CPI, etc.) |
| `model.py` | Trains logistic regression, random forest, and XGBoost; logs all runs to MLflow; supports `--ticker` flag |
| `analyze.py` | Backtests the long-or-flat strategy; computes Sharpe ratio and Jensen's Alpha vs SPY |
| `api.py` | FastAPI service; trains models on startup and serves live predictions |
| `dashboard.py` | Streamlit analyst dashboard; calls the API and visualizes predictions |

---

## Limitations and Honest Caveats

- **Short test window:** ~172 trading days per ticker. Model selection by Sharpe at this sample size carries meaningful variance — results should be interpreted with caution.
- **No transaction costs:** The backtest assumes zero commissions, bid-ask spread, or slippage. Real returns would be lower.
- **Survivorship bias:** All 9 tickers are currently traded large-caps. Failed or delisted companies are not represented.
- **Macro staleness:** Macro features are sourced from a local CSV and are not fetched live — refresh periodically with `macro.py`.
- **Not financial advice:** This is an academic project. Past strategy performance does not guarantee future results.

---

## Project Context

Built as a final project for BANA7075 Machine Learning Design at the University of Cincinnati. The goal was to demonstrate a complete ML system — from raw data ingestion through live model serving — using real financial data and production-grade tooling (MLflow, FastAPI, Streamlit).
