# AlphaLens — Quantitative Stock Screener & Backtesting Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![PPO](https://img.shields.io/badge/RL-PPO%20%28stable--baselines3%29-purple)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google)
![Market](https://img.shields.io/badge/Market-NSE%20India-green)

A factor-based quantitative stock screener and backtesting engine for the Indian NSE market, combining **classical factor analysis**, **XGBoost ML signal generation**, **PPO reinforcement learning**, and a **Gemini-powered AI analyst** — all in a single interactive Streamlit dashboard.

---

## What It Does

AlphaLens downloads real historical price data for 25 Nifty 50 stocks and runs three parallel alpha generation strategies:

| Layer | Method | What It Solves |
|---|---|---|
| **Factor Model** | 5 quantitative factors scored and ranked | Which stocks have the strongest systematic signals right now? |
| **ML Model** | XGBoost classifier with SHAP explainability | Which stocks are statistically likely to beat Nifty 50 next month? |
| **RL Agent** | PPO agent on a custom gymnasium environment | Can a policy learn portfolio allocation purely from factor signals and rewards? |
| **LLM Analyst** | Google Gemini API | Plain-English explanation of every signal and portfolio decision |

All strategies are backtested against the **Nifty 50 benchmark** using a walk-forward engine with no lookahead bias.

---

## Features

### Factor Screener
- Computes 5 quantitative factors from raw OHLCV price data
- Normalises factors per rebalancing period using `StandardScaler`
- Adjustable factor weights via sidebar sliders
- Interactive heatmap, bar chart, and ranked table

### Backtester
- Monthly rebalancing, equal-weight long-only portfolio
- Strict no-lookahead: factors at month M computed only from data up to month M
- Equity curve vs Nifty 50, drawdown chart, rolling Sharpe ratio
- Metrics: Total Return, CAGR, Sharpe Ratio, Max Drawdown, Alpha, Beta, Calmar Ratio

### XGBoost ML Model
- Walk-forward training: predicts which stocks outperform Nifty 50 next month
- Label: `1` if stock return > benchmark return that month, else `0`
- 5-fold cross-validation accuracy reported
- SHAP values for factor-level explainability

### PPO Reinforcement Learning Agent
- Custom `gymnasium` environment with portfolio rebalancing as a sequential decision problem
- **State:** 5 factor scores × 25 stocks + normalized portfolio value (126-dim vector)
- **Action:** Binary hold/no-hold per stock (`MultiBinary(25)`)
- **Reward:** Monthly portfolio return − Nifty 50 return (pure alpha signal)
- Trained with `stable-baselines3` PPO
- Side-by-side equity curve comparison: Factor vs RL vs Nifty 50

### Gemini AI Analyst
- Per-stock analyst notes citing specific factor numbers
- Portfolio-level summary with risk and factor exposure commentary
- Interactive chat panel — ask questions about the portfolio in natural language

---

## Quantitative Factors

All factors are computed from raw OHLCV price data with no external data sources required.

| Factor | Formula | Signal |
|---|---|---|
| `momentum_12_1` | Return from 12 months ago to 1 month ago | Trend-following — skips last month to avoid reversal |
| `momentum_1m` | 1-month price return | Short-term price continuation |
| `volatility_60d` | 60-day rolling std of daily returns × √252 | Risk — lower volatility scored higher by default |
| `rsi_14` | 14-day Relative Strength Index | Overbought (>70) / Oversold (<30) |
| `ma_ratio` | Current price ÷ 200-day moving average | Trend direction — above 1.0 means uptrend |

> **Why momentum?** In Indian markets, information asymmetry and retail-driven price behaviour make momentum signals particularly persistent compared to developed markets.

---

## Tech Stack

| Component | Library |
|---|---|
| Data | `yfinance` (NSE tickers, e.g. `RELIANCE.NS`) |
| Data processing | `pandas`, `numpy` |
| Factor normalisation | `scikit-learn` (`StandardScaler`) |
| ML signal | `xgboost`, `shap` |
| RL agent | `stable-baselines3` (PPO), `gymnasium` |
| LLM integration | `google-generativeai` (Gemini 1.5 Flash) |
| Visualisation | `plotly` |
| Web app | `streamlit` |
| Benchmark | Nifty 50 via `^NSEI` ticker |

---

## Project Structure

```
AlphaLens/
│
├── app/
│   └── main.py               ← Streamlit app (4 tabs: Screener, ML, RL, LLM)
│
├── engine/
│   ├── data_pipeline.py      ← yfinance download, factor computation, disk cache
│   ├── screener.py           ← factor normalisation, composite scoring, ranking
│   ├── backtester.py         ← walk-forward monthly backtest engine
│   ├── metrics.py            ← Sharpe, drawdown, alpha/beta, CAGR, Calmar
│   ├── ml_model.py           ← XGBoost training, prediction, SHAP values
│   └── rl_agent.py           ← gymnasium environment, PPO training, evaluation
│
├── llm/
│   └── analyst.py            ← Gemini API: stock notes, portfolio summary, chat
│
├── data/                     ← cached price data (auto-generated, gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/your-username/alphalens.git
cd alphalens

pip install -r requirements.txt
```

**Set your Gemini API key** (free at [aistudio.google.com](https://aistudio.google.com)):

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "your_key_here"

# macOS / Linux
export GEMINI_API_KEY="your_key_here"
```

> The app runs without a Gemini key — the LLM tab falls back to rule-based analysis.

---

## Usage

```bash
streamlit run app/main.py
```

The app opens at `http://localhost:8501`. On first run it downloads ~3 years of NSE price data for 25 stocks (takes 1–2 minutes). Data is cached locally — all subsequent runs are instant.

### Tab Guide

| Tab | What to do |
|---|---|
| **Screener & Backtest** | Opens automatically with factor rankings and equity curve |
| **ML Model** | Click **Train ML Model** — takes ~1 minute |
| **RL Agent** | Click **Train RL Agent** — choose timesteps (5k = fast, 20k = thorough) |
| **LLM Analyst** | Click **Generate AI Portfolio Analysis** or type a question in the chat |

Use the **sidebar** to adjust the number of top stocks held, data period (2y or 3y), and individual factor weights. All charts update automatically.

---

## Key Design Decisions

### No Lookahead Bias
The single most common mistake in backtesting. In AlphaLens, every factor computation at month M uses only price data available up to month M. Rebalancing happens at the start of month M+1 after signals are locked. The `compute_factors_at_date()` function enforces this strictly.

### Risk-Free Rate
Sharpe ratio uses **6.5%** as the risk-free rate — the approximate Indian RBI repo rate — not the US T-bill rate commonly used in Western quant literature.

### Factor Normalisation Scope
Factors are normalised **within each rebalancing period**, not across the full dataset. Cross-period normalisation would leak future distributional information into past signals — a subtle form of lookahead bias.

### RL Reward Design
The PPO agent's reward is `portfolio_return − benchmark_return` (monthly alpha), not raw return. This forces the agent to learn risk-adjusted outperformance rather than simply maximising volatile returns.

---

## Stock Universe

25 large-cap NSE stocks covering major sectors:

```
RELIANCE  TCS       INFY      HDFCBANK  ICICIBANK
HINDUNILVR SBIN     BHARTIARTL ITC      KOTAKBANK
LT        AXISBANK  ASIANPAINT MARUTI   SUNPHARMA
TITAN     ULTRACEMCO WIPRO    HCLTECH   BAJFINANCE
NESTLEIND TECHM     POWERGRID  NTPC     ONGC
```

Benchmark: **Nifty 50** (`^NSEI`)

---

## Performance Metrics Explained

| Metric | Meaning | Target |
|---|---|---|
| **Sharpe Ratio** | Return per unit of risk (vs 6.5% RFR) | > 1.0 is good |
| **Max Drawdown** | Worst peak-to-trough loss | Lower is better |
| **Alpha** | Annualised excess return vs Nifty 50 | Positive |
| **Beta** | Sensitivity to Nifty 50 moves | < 1.0 means less market exposure |
| **Calmar Ratio** | CAGR ÷ Max Drawdown | Higher is better |
| **CAGR** | Compound Annual Growth Rate | Higher than benchmark |

---

## Requirements

```
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
plotly>=5.18.0
yfinance>=0.2.36
xgboost>=2.0.0
shap>=0.44.0
stable-baselines3>=2.2.0
gymnasium>=0.29.0
google-generativeai>=0.5.0
python-dotenv>=1.0.0
```

---

## Notes

- **Data period:** Minimum 2 years required. The 12-month momentum factor needs a full year of history as burn-in before the first usable signal can be computed.
- **Data source:** All data is sourced from Yahoo Finance via `yfinance`. NSE tickers use the `.NS` suffix (e.g. `RELIANCE.NS`).
- **Cache:** Downloaded price data is cached in `data/` as pickle files (24-hour TTL). If data seems stale, click **Clear data cache & reload** in the sidebar.
- **RL training time:** Scales with timesteps. 10k steps takes ~2–3 minutes on a standard laptop CPU.

---

*Built as a portfolio project demonstrating quantitative finance, machine learning, and reinforcement learning applied to Indian equity markets.*
