"""Narrative and analysis cells of notebooks/00_complete_analysis.ipynb.

Each entry is (kind, text). kind is "md", "code", "toolkit" (all src/tfms modules) or
"sql" (all files in sql/). Edit this file, then run scripts/build_notebook.py.
"""

CELLS = [
# ============================================================================ 1-4
("md", r"""
# Financial Market Analytics and Machine Learning for Stock Trend Forecasting

**Author:** Duc Huy Nguyen ([github.com/huynd2174](https://github.com/huynd2174)) &nbsp;·&nbsp; originally a university project (TFMS), rebuilt in December 2026.

## 1. Project overview

This notebook studies five large US technology stocks (AAPL, AMZN, GOOG, MSFT, TSLA) from January 2020 to February 2023 and asks a practical question: **what can and cannot be forecast from daily price and volume data?**

### Built on the original project

The original TFMS project (four notebooks, kept unchanged in `notebooks/legacy/`) is the base of this notebook. Each original component is kept, re-run and corrected, then extended:

| Original notebook | What it did | Kept | Fixed | Where |
|---|---|---|---|---|
| `RFR__.ipynb` | Random Forest + GridSearchCV predicting `Adj Close` | Model, grid (`n_estimators` 100/200/300 × `min_samples_leaf` 1/5/10), OHLCV inputs, target | Same-day `Close` was an input for the same day's `Adj Close` and the split was random → previous-day inputs, chronological split, `TimeSeriesSplit` CV | §13.1, §13.2 |
| `LSTM_.ipynb` | 2 × LSTM(50) + Dense on GOOG `Close`, lookback 1, 100 epochs | Architecture, optimiser, loss, epochs, batch size, lookback, 80/20 time split | Scaler fitted on the whole series (test leak), first test day dropped, no baseline → scaler fitted on training data only, run on all 5 tickers, compared with "tomorrow = today" | §13.2 |
| `correlation_analysis.ipynb` | Correlation of each method's one forecast with the actual close across 5 tickers (n = 5) | Comparison of RFR, LSTM and actual prices | n = 5 → correlation over the whole test period per ticker, on prices and on returns, next to the naive forecast | §13.2 |
| `SA_.ipynb` | NewsAPI headlines scored with TextBlob | TextBlob scoring and labels | Hard-coded API key removed; headlines aligned to the trading day they could inform | §14.1 |

**Extensions** added on top: data quality checks, financial EDA, SQL analytics, a pooled 30-feature benchmark with XGBoost/LightGBM, direction classification, volatility forecasting and a cost-aware backtest.

It covers the full workflow in one run:

1. data quality checks on the raw Yahoo Finance exports;
2. financial exploratory analysis: returns, volatility, drawdowns, correlation, volume and market regimes;
3. SQL analytics (window functions, CTEs, gaps-and-islands) with SQLite;
4. the original pipeline (Random Forest, LSTM, correlation analysis, sentiment) re-run with its leaks fixed;
5. extended, leakage-free machine learning for three targets: next-day **return** (regression), next-day **direction** (classification) and next-day **volatility** (regression);
6. a research backtest with transaction costs, compared with buy-and-hold.

The notebook runs top to bottom with *Run All* on Kaggle (CPU) or locally, needs no API key and finishes in a few minutes. Set `FAST = True` in section 5 (or the environment variable `TFMS_FAST=1`) for a quick pipeline check.
"""),
("md", r"""
## 2. Business context

Retail investors and junior analysts are often shown charts in which a model's predicted price line sits almost exactly on top of the real one. Those charts usually come from one of two mistakes: (a) the model is given information from the day it is predicting, or (b) the evaluation compares *price levels*, where "tomorrow ≈ today" already scores R² above 0.95.

For a portfolio or risk team the useful questions are different:

* Does a model beat the **random-walk** benchmark (tomorrow's price = today's close) out of sample?
* Is a directional signal good enough to survive **transaction costs**?
* Which quantities *are* forecastable? Volatility is the classic candidate, and it matters for position sizing and risk limits.

The goal of this notebook is an honest, reproducible answer, not a profitable-looking backtest.
"""),
("md", r"""
## 3. Research questions

| # | Question | Where |
|---|---|---|
| Q1 | How did return, risk and drawdown differ across the five stocks between 2020 and 2023? | §10.1–10.4 |
| Q2 | Are daily returns normal and independent, or do they show fat tails and volatility clustering? | §10.5–10.6 |
| Q3 | How correlated are the stocks, and does correlation rise in sell-offs? | §10.3 |
| Q4 | Why did the original model report R² ≈ 0.9997, and how do the original Random Forest and LSTM perform once fixed? | §13.1–13.2 |
| Q5 | Can ML models beat a naive baseline at forecasting next-day returns or direction? | §13.3–13.4 |
| Q6 | Is next-day volatility forecastable, and by how much? | §13.5 |
| Q7 | Would any of these signals have improved a simple long-only strategy after costs, in more than one market regime? | §14–14.2 |
"""),
("md", r"""
## 4. Dataset description

Five CSV files exported from Yahoo Finance, one per ticker, shipped in `data/raw/` of the repository (and attachable on Kaggle as a dataset).

| Column | Meaning |
|---|---|
| `Date` | Trading day (US market calendar) |
| `Open`, `High`, `Low`, `Close` | Unadjusted daily prices in USD (split-adjusted by Yahoo) |
| `Adj Close` | Close adjusted for dividends and splits; used for all return calculations |
| `Volume` | Shares traded |

Coverage: 2020-01-02 to 2023-02-10 (TSLA from 2020-01-13), 784 trading days per ticker (777 for TSLA). The period contains the COVID crash (Feb–Mar 2020), the 2020–2021 rally and the 2022 bear market, which is useful for testing models across regimes. A full data dictionary is in `docs/data_dictionary.md`.
"""),
# ============================================================================ 5 setup
("md", r"""
## 5. Environment setup

What we do: import libraries, fix random seeds and locate the data and output folders.

* **Data:** the loader checks `TFMS_DATA_DIR`, then any folder under `/kaggle/input/` that contains `AAPL.csv`, then `data/raw/` in the repository. No absolute paths.
* **Outputs:** figures and metric tables go to `/kaggle/working/outputs/` on Kaggle and to `reports/` locally.
* **Optional libraries:** XGBoost and LightGBM are pre-installed on Kaggle. If they are missing locally, those models are skipped with a message rather than failing.
"""),
("code", r"""
import os, sys, json, time, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

FAST = os.environ.get("TFMS_FAST", "0") == "1"   # True = quick smoke test (fewer trees, quarterly refits, no tuning)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

ON_KAGGLE = Path("/kaggle/working").exists()
# Repository root when run from a clone (notebooks/ is one level down); otherwise the working dir.
REPO_ROOT = next((p for p in [Path.cwd(), Path.cwd().parent] if (p / "data" / "raw").exists()), Path.cwd())
OUT_DIR = Path("/kaggle/working/outputs") if ON_KAGGLE else REPO_ROOT / "reports"
FIG_DIR, METRIC_DIR = OUT_DIR / "figures", OUT_DIR / "metrics"
for d in (FIG_DIR, METRIC_DIR):
    d.mkdir(parents=True, exist_ok=True)

pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
pd.set_option("display.width", 160)
T0 = time.time()
print(f"python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__}")
def show_path(p):
    # print repository-relative paths locally so no machine-specific path ends up in the saved notebook
    p = Path(p)
    return str(p) if ON_KAGGLE or REPO_ROOT not in p.parents else "<repo>/" + str(p.relative_to(REPO_ROOT))

print(f"Kaggle: {ON_KAGGLE} | outputs -> {show_path(OUT_DIR)}")
"""),
("md", r"""
### 5.1 Project toolkit

The next cells define the reusable functions of the project. They are identical to the Python package in `src/tfms/` of the repository (a test fails if they drift apart) and are copied here so the notebook runs on its own on Kaggle. Each cell starts with the module it comes from. You can collapse them and read on; every function is used and explained in the sections below.
"""),
("toolkit", ""),
("code", r"""
set_style()
EXEC_STATUS = {}
cfg = Config(fast=FAST, seed=SEED)
print(cfg.as_dict())
"""),
# ============================================================================ 6-8 data
("md", r"""
## 6. Data loading
"""),
("code", r"""
DATA_DIR = find_data_dir()
print("Data folder:", show_path(DATA_DIR))
raw = {t: pd.read_csv(DATA_DIR / f"{t}.csv") for t in TICKERS}
panel = load_panel(TICKERS, DATA_DIR)
print(f"{len(panel):,} ticker-days, {panel['Date'].nunique()} trading dates, "
      f"{panel['Date'].min().date()} to {panel['Date'].max().date()}")
panel.head()
"""),
("md", r"""
## 7. Data quality assessment

What we check, per file: missing values, duplicate dates, non-positive prices, OHLC consistency (Low ≤ Close ≤ High), zero-volume days and calendar gaps. We also compare `Close` with `Adj Close`, because using the unadjusted close for returns would treat dividend payments as price drops.
"""),
("code", r"""
dq = pd.DataFrame({t: quality_report(df) for t, df in raw.items()}).T
adj = {t: float((df["Adj Close"] / df["Close"]).iloc[0]) for t, df in raw.items()}
dq["adj_factor_first_day"] = pd.Series(adj)
gaps = {t: int((pd.to_datetime(df["Date"]).diff().dt.days > 4).sum()) for t, df in raw.items()}
dq["gaps_over_4_calendar_days"] = pd.Series(gaps)
dq.to_csv(METRIC_DIR / "data_quality.csv")
dq
"""),
("md", r"""
**What we found.** All five files are clean: no missing values, no duplicate dates, no non-positive prices, no OHLC inconsistencies and no zero-volume days. The only gaps longer than four calendar days are market holidays. AAPL and MSFT pay dividends, so their adjusted close is a few percent below the raw close at the start of the sample (factor 0.978 and 0.972); AMZN, GOOG and TSLA paid none, so the two columns match.

**Why it matters.** Returns are computed from `Adj Close`. The original notebooks used the raw `Close` in some places and `Adj Close` in others, and used `Close` as an input to predict `Adj Close` on the same day, which is the leak analysed in §13.1.
"""),
("md", r"""
## 8. Data cleaning

The raw data needs very little cleaning, but the loader still enforces the rules so that a new export cannot silently break the analysis: rows with missing values are dropped, duplicate dates keep the last record, rows are sorted by date, and non-positive prices raise an error. TSLA starts 7 trading days later than the others; we keep the unbalanced panel instead of trimming the other tickers, and every cross-sectional average uses the tickers available on that date.
"""),
("code", r"""
prices = wide(panel, "Adj Close")
volume = wide(panel, "Volume")
rets = daily_returns(prices)
ew_ret = rets.mean(axis=1).rename("Equal-weight")      # daily-rebalanced equal-weight portfolio
print("Price matrix:", prices.shape, "| missing cells (TSLA's first days):", int(prices.isna().sum().sum()))
"""),
# ============================================================================ 9 features
("md", r"""
## 9. Feature engineering

**Rule:** a feature for day *t* may only use information available at the close of day *t − 1*. Every indicator is computed on the raw series and then shifted by one day. The target for day *t* is the close-to-close return from *t − 1* to *t*. A unit test (`test_features_do_not_see_the_future`) multiplies all prices from day *t* onward by 3 and checks that no feature on day *t* changes.

| Group | Features |
|---|---|
| Lagged returns | returns at lags 1–5, 5- and 20-day mean and standard deviation |
| Trend | price relative to SMA20, SMA50 and EMA12; SMA5/SMA20; 10-day momentum |
| Oscillators | RSI(14), MACD line, signal and histogram (scaled by price), Bollinger %b and band width |
| Volatility | ATR(14) / price, daily high-low range, absolute returns (lag 1 and 5-day mean) |
| Volume | log volume change, 20-day volume z-score |
| Market | equal-weight market return (lag 1, 5-day mean), market 20-day volatility, stock return relative to market |

Targets: `target_ret` (next-day return, regression), `target_up` (1 if the next-day return is positive, classification) and `target_absret` (absolute next-day return, a proxy for daily volatility).
"""),
("code", r"""
feat = build_panel_features(panel)
print(f"Feature table: {feat.shape[0]:,} rows x {len(ALL_FEATURES)} features, "
      f"{feat['Date'].min().date()} to {feat['Date'].max().date()} (first ~50 days used as indicator warm-up)")
assert feat[ALL_FEATURES].notna().all().all()
feat[["Date", "Ticker"] + ALL_FEATURES[:6] + ["rsi14", "macd", "target_ret", "target_up"]].tail()
"""),
("md", r"""
The next chart shows the indicators on AAPL for the last year of the sample. It is a visual check that the formulas behave as expected (RSI bounded between 0 and 100, Bollinger bands widening in volatile periods), not a trading signal.
"""),
("code", r"""
aapl = panel[panel.Ticker == "AAPL"].set_index("Date")
c = aapl["Adj Close"]
bb = bollinger(c, 20); mid = sma(c, 20); sd = c.rolling(20).std()
m = macd(c) * c.values[:, None]   # back to price units for display
r = rsi(c, 14)
w = c.index >= "2022-02-01"
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
ax = axes[0]
ax.fill_between(c.index[w], (mid - 2 * sd)[w], (mid + 2 * sd)[w], color=HIGHLIGHT, alpha=0.12, lw=0, label="Bollinger band (20, 2σ)")
ax.plot(c.index[w], c[w], color="#191919", lw=1.4, label="Adjusted close")
ax.plot(c.index[w], sma(c, 50)[w], color=PALETTE[1], lw=1.4, label="SMA 50")
ax.set_ylabel("USD"); ax.legend(loc="upper right", ncol=3)
ax.set_title("AAPL price with trend and volatility indicators (Feb 2022 – Feb 2023)")
axes[1].plot(r.index[w], r[w], color=PALETTE[6], lw=1.3)
axes[1].axhline(70, color=NEUTRAL, ls="--", lw=1); axes[1].axhline(30, color=NEUTRAL, ls="--", lw=1)
axes[1].set_ylim(0, 100); axes[1].set_ylabel("RSI (14)")
axes[2].bar(m.index[w], m["macd_hist"][w], color=np.where(m["macd_hist"][w] >= 0, PALETTE[2], PALETTE[7]), width=1.0)
axes[2].plot(m.index[w], m["macd"][w], color="#191919", lw=1.2, label="MACD")
axes[2].plot(m.index[w], m["macd_signal"][w], color=PALETTE[1], lw=1.2, label="Signal")
axes[2].set_ylabel("MACD (USD)"); axes[2].legend(loc="upper left", ncol=2)
fig.tight_layout(); save(fig, "11_technical_indicators_aapl", FIG_DIR); plt.show()
"""),
# ============================================================================ 10 EDA
("md", r"""
## 10. Exploratory data analysis

### 10.1 Growth and risk-return profile (Q1)

What we do: compound each stock's daily adjusted returns into a growth-of-$1 curve and compute annualised return, volatility, Sharpe ratio (risk-free rate = 0) and maximum drawdown.
"""),
("code", r"""
growth = (1 + rets).cumprod()
growth.iloc[0] = growth.iloc[0].fillna(1.0)
ew_growth = (1 + ew_ret).cumprod()
fig, ax = plt.subplots(figsize=(12, 5.2))
for t in TICKERS:
    s = growth[t].dropna()
    ax.plot(s.index, s, color=TICKER_COLORS[t], lw=1.6)
ax.plot(ew_growth.index, ew_growth, color=NEUTRAL, lw=2.2, ls="--")
ax.axvspan(pd.Timestamp("2020-02-19"), pd.Timestamp("2020-03-23"), color=MUTED, alpha=0.35, lw=0)
ax.text(pd.Timestamp("2020-02-22"), ax.get_ylim()[1] * 0.93, "COVID crash", fontsize=9, color="#333333")
ax.axvspan(pd.Timestamp("2022-01-03"), prices.index[-1], color=HIGHLIGHT, alpha=0.06, lw=0)
ax.text(pd.Timestamp("2022-01-10"), ax.get_ylim()[1] * 0.93, "Model test period", fontsize=9, color="#333333")
ax.set_yscale("log"); ax.set_ylabel("Growth of $1 (log scale)")
ax.set_yticks([0.5, 1, 2, 4, 8, 16]); ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}x"))
ax.set_xlim(prices.index[0], prices.index[-1] + pd.Timedelta(days=150))
ax.set_ylim(0.5, 16)
ends = [(growth[t].dropna().iloc[-1], f"{t}  {growth[t].dropna().iloc[-1]:.2f}x") for t in TICKERS]
ends.append((ew_growth.iloc[-1], f"Equal-weight (dashed)  {ew_growth.iloc[-1]:.2f}x"))
label_line_ends(ax, ends, prices.index[-1], log=True)
ax.set_title("Growth of $1 invested at the start of the sample (adjusted for dividends)")
fig.tight_layout(); save(fig, "01_growth_of_1usd", FIG_DIR); plt.show()

rr = risk_return_table(pd.concat([rets, ew_ret], axis=1))
rr.to_csv(METRIC_DIR / "risk_return.csv")
rr[["start", "days", "total_return_pct", "ann_return_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct",
    "worst_day_pct", "best_day_pct"]]
"""),
("code", r"""
fig, ax = plt.subplots(figsize=(8.5, 5.5))
for t in list(TICKERS) + ["Equal-weight"]:
    x, y = rr.loc[t, "ann_vol_pct"], rr.loc[t, "ann_return_pct"]
    col = TICKER_COLORS.get(t, NEUTRAL)
    ax.scatter(x, y, s=140, color=col, edgecolor="white", linewidth=2, zorder=3, marker="o" if t in TICKERS else "D")
    ax.annotate(f"{t}\nSharpe {rr.loc[t, 'sharpe']:.2f}", (x, y), xytext=(9, -4), textcoords="offset points", fontsize=9.5)
ax.set_xlabel("Annualised volatility (%)"); ax.set_ylabel("Annualised return (%)")
ax.set_title("Risk vs return, Jan 2020 – Feb 2023")
ax.set_xlim(left=0); ax.axhline(0, color=NEUTRAL, lw=0.8)
fig.tight_layout(); save(fig, "07_risk_return", FIG_DIR); plt.show()
"""),
("md", r"""
**What we found (Q1).** TSLA dominates: +463% total return and the highest Sharpe ratio (1.14), but with about twice the volatility of the others (72.6% a year) and a 73.6% maximum drawdown, so an investor needed to sit through losing three quarters of the peak value. AAPL (+106%, Sharpe 0.82) and MSFT (+68%, 0.66) were the steadier performers; AMZN ended almost flat (+2.9%, Sharpe 0.22) after a 56% drawdown. The equal-weight portfolio returned +122% with 35.9% volatility: holding TSLA did not raise portfolio volatility much above the calmest single stocks (MSFT 34.7%, GOOG 35.0%), but the high correlations of §10.3 kept diversification limited. Values: `reports/metrics/risk_return.csv`.

**Why it matters.** Raw return rankings hide risk. Any model or strategy later in the notebook is compared on Sharpe ratio and drawdown, not only on total return.
"""),
("md", r"""
### 10.2 Volatility over time and drawdowns
"""),
("code", r"""
roll_vol = rets.rolling(21).std() * np.sqrt(252)
dd = drawdowns(prices)
fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
for t in TICKERS:
    axes[0].plot(roll_vol.index, roll_vol[t], color=TICKER_COLORS[t], lw=1.3, label=t)
    axes[1].plot(dd.index, dd[t], color=TICKER_COLORS[t], lw=1.3, label=t)
axes[0].set_ylabel("21-day annualised volatility"); pct_axis(axes[0])
axes[0].set_title("Rolling volatility: spikes in the COVID crash and through 2022")
axes[0].legend(ncol=5, loc="upper right")
axes[1].set_ylabel("Drawdown from running peak"); pct_axis(axes[1])
axes[1].set_title("Drawdowns: four of five stocks hit their worst level in late 2022")
for t in TICKERS:
    i = dd[t].idxmin()
    axes[1].annotate(f"{t} {dd[t].min():.0%}", (i, dd[t].min()), xytext=(4, -12), textcoords="offset points", fontsize=8.5)
fig.tight_layout(); save(fig, "03_volatility_and_drawdowns", FIG_DIR); plt.show()

max_dd = pd.DataFrame({"max_drawdown_pct": dd.min() * 100, "trough_date": dd.idxmin().dt.date,
                       "peak_date": [prices[t][:dd[t].idxmin()].idxmax().date() for t in TICKERS]})
max_dd
"""),
("md", r"""
**What we found.** Volatility is not constant: it jumps in March 2020, falls through 2021 and rises again in 2022. AAPL's worst drawdown was the COVID crash (−31%, trough 23 March 2020); for the other four the worst came in the 2022 bear market, from peaks in July–November 2021 to troughs between November 2022 and January 2023 (AMZN −56%, GOOG −45%, MSFT −37%, TSLA −74%). Volatility comes in clusters, which §10.5 tests formally and §13.4 exploits.
"""),
("md", r"""
### 10.3 Correlation and diversification (Q3)
"""),
("code", r"""
corr = rets.corr()
pairs = [(a, b) for i, a in enumerate(TICKERS) for b in TICKERS[i + 1:]]
roll_corr = pd.concat([rets[a].rolling(63).corr(rets[b]) for a, b in pairs], axis=1).mean(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIVERGING, vmin=-1, vmax=1, square=True, ax=axes[0],
            cbar_kws={"shrink": 0.75}, linewidths=2, linecolor="white")
axes[0].set_title("Correlation of daily returns"); axes[0].set_xlabel(""); axes[0].set_ylabel("")
axes[1].plot(roll_corr.index, roll_corr, color=HIGHLIGHT, lw=1.6, label="Average pairwise correlation (63-day)")
ax2v = roll_vol.mean(axis=1)
axes[1].fill_between(ax2v.index, 0, ax2v / ax2v.max(), color=MUTED, alpha=0.35, lw=0, label="Average volatility (scaled to max = 1)")
axes[1].set_ylim(0, 1); axes[1].legend(loc="lower left")
axes[1].set_title("Correlation rises when volatility is high")
fig.tight_layout(); save(fig, "05_correlation", FIG_DIR); plt.show()
cv = pd.concat([roll_corr.rename("corr"), ax2v.rename("vol")], axis=1).dropna()
print(f"Mean pairwise correlation: {corr.values[np.triu_indices(5, 1)].mean():.2f} | "
      f"Spearman corr(rolling correlation, rolling volatility) = {cv['corr'].corr(cv['vol'], method='spearman'):.2f}")
"""),
("md", r"""
**What we found (Q3).** The five stocks are strongly correlated: the mean pairwise correlation of daily returns is 0.63, highest for GOOG–MSFT (0.82) and AAPL–MSFT (0.80), and lowest for TSLA (0.44–0.52 with the others). The 63-day rolling correlation moves with volatility (Spearman 0.53): diversification within big tech is weakest exactly when it is needed most. A real portfolio would need assets outside this sector.
"""),
("md", r"""
### 10.4 Trading volume
"""),
("code", r"""
vol_ratio = volume / volume.rolling(20).mean().shift(1)
abs_r = rets.abs()
rows = []
for t in TICKERS:
    d = pd.concat([vol_ratio[t].rename("vr"), abs_r[t].rename("ar")], axis=1).dropna()
    d["bucket"] = pd.qcut(d["vr"], 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
    rows.append(d.groupby("bucket", observed=True)["ar"].mean().rename(t))
vb = pd.concat(rows, axis=1) * 100
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(vb)); wdt = 0.16
for i, t in enumerate(TICKERS):
    ax.bar(x + (i - 2) * wdt, vb[t], width=wdt - 0.02, color=TICKER_COLORS[t], label=t)
ax.set_xticks(x, vb.index); ax.set_xlabel("Volume relative to trailing 20-day average (quintile)")
ax.set_ylabel("Average absolute daily return (%)"); ax.legend(ncol=5)
ax.set_title("High-volume days are big-move days")
fig.tight_layout(); save(fig, "08_volume_vs_move_size", FIG_DIR); plt.show()
vb.round(2)
"""),
("md", r"""
**What we found.** For every ticker, the average absolute move rises steadily from the lowest to the highest volume quintile: from 0.8–1.1% to 2.7–3.1% for the four large caps and from 1.7% to 5.3% for TSLA. Unusual volume coincides with large price moves (earnings, macro news), but this is a same-day association: volume and the move happen together, so it says nothing about the *direction* of the next day.
"""),
("md", r"""
### 10.5 Distribution of returns and volatility clustering (Q2)

What we test:
* **Normality:** skewness, excess kurtosis and the Jarque–Bera test.
* **Stationarity:** Augmented Dickey–Fuller on log prices and on returns.
* **Autocorrelation:** Ljung–Box (10 lags) on returns and on squared returns. Autocorrelated squared returns mean volatility clusters.
"""),
("code", r"""
stat = stationarity_and_autocorrelation(prices)
stat = stat.join(rr[["skew", "excess_kurtosis", "jarque_bera_p"]])
stat.to_csv(METRIC_DIR / "stationarity_autocorrelation.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
pooled = (rets / rets.std()).stack().to_numpy()
grid = np.linspace(-6, 6, 400)
axes[0].hist(pooled, bins=120, density=True, color=HIGHLIGHT, alpha=0.75, label="Standardised daily returns (all tickers)")
axes[0].plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color="#191919", lw=1.6, label="Normal distribution")
axes[0].set_yscale("log"); axes[0].set_ylim(1e-4, 1); axes[0].set_xlim(-6, 6)
tail = (np.abs(pooled) > 4).mean()
axes[0].set_title(f"Fat tails: {tail:.2%} of days beyond ±4σ (normal: 0.006%)")
axes[0].set_xlabel("Return in standard deviations"); axes[0].legend(loc="upper right", fontsize=9)
lags = range(1, 21)
acf_r = [ew_ret.autocorr(k) for k in lags]
acf_a = [ew_ret.abs().autocorr(k) for k in lags]
band = 1.96 / np.sqrt(len(ew_ret))
axes[1].bar(np.array(list(lags)) - 0.2, acf_r, width=0.4, color=MUTED, label="Returns")
axes[1].bar(np.array(list(lags)) + 0.2, acf_a, width=0.4, color=HIGHLIGHT, label="Absolute returns")
axes[1].axhspan(-band, band, color=PALETTE[1], alpha=0.12, lw=0, label="95% band for zero autocorrelation")
axes[1].set_xlabel("Lag (trading days)"); axes[1].set_ylabel("Autocorrelation")
axes[1].set_title("Equal-weight portfolio: direction is noise, size is persistent")
axes[1].legend(loc="upper right", fontsize=9)
fig.tight_layout(); save(fig, "02_return_distribution_and_acf", FIG_DIR); plt.show()
stat
"""),
("md", r"""
**What we found (Q2).**
* Returns are **not normal**: excess kurtosis is positive for every ticker and Jarque–Bera rejects normality with p ≈ 0. Extreme days are far more common than a normal model predicts.
* Log **prices are non-stationary** (ADF p-values well above 0.05) while **returns are stationary** (ADF p ≈ 0). This is why the models forecast returns, not price levels.
* **Returns** show a small negative lag-1 autocorrelation over the full sample (−0.15 to −0.22 for AAPL, GOOG and MSFT; Ljung–Box rejects independence for those three). The table below shows that this short-term reversal was mostly a 2020 crash-period effect (down to −0.41 for MSFT); in 2021 and 2022 it lies between −0.06 and +0.05 for every ticker. The six weeks of 2023 are too short to read anything into.
* **Absolute returns** have positive autocorrelation (0.11–0.34 at lag 1) that decays slowly over 20 lags, and Ljung–Box on squared returns rejects independence for every ticker (p ≈ 0).

**Why it matters.** This is the central empirical fact of the notebook: the *direction* of tomorrow's move is close to unpredictable from past prices, and the little structure there was did not persist, but the *size* of the move is persistently predictable. §13 tests both claims with models.
"""),
("code", r"""
ac_year = rets.groupby(rets.index.year).apply(lambda g: g.apply(lambda s: s.autocorr(1)))
ac_year.index.name = "year"
print("Lag-1 autocorrelation of daily returns by calendar year")
ac_year.round(3)
"""),
("md", r"""
### 10.6 Market regimes

What we do: label each day by the tercile of the equal-weight portfolio's trailing 21-day volatility and compare average returns across regimes. This is descriptive only: the labels use the whole sample to set the tercile cut-offs, so they are never used as model features.
"""),
("code", r"""
reg = volatility_regimes(ew_ret)
rg = pd.DataFrame({"ret": ew_ret, "regime": reg}).dropna()
summary_reg = rg.groupby("regime", observed=True)["ret"].agg(
    days="count", mean_daily_ret_pct=lambda s: s.mean() * 100, daily_vol_pct=lambda s: s.std() * 100,
    share_up_days_pct=lambda s: (s > 0).mean() * 100)
fig, ax = plt.subplots(figsize=(12, 4.4))
ax.plot(ew_growth.index, ew_growth, color="#191919", lw=1.4)
colors = {"Low vol": PALETTE[2], "Mid vol": PALETTE[3], "High vol": PALETTE[7]}
for name, col in colors.items():
    mask = (reg == name).reindex(ew_growth.index, fill_value=False)
    ax.fill_between(ew_growth.index, ew_growth.min() * 0.95, ew_growth.max() * 1.02, where=mask, color=col, alpha=0.18, lw=0, label=name)
ax.set_ylabel("Equal-weight growth of $1"); ax.legend(ncol=3, loc="upper left")
ax.set_title("Volatility regimes of the equal-weight portfolio (21-day realised volatility terciles)")
fig.tight_layout(); save(fig, "10_volatility_regimes", FIG_DIR); plt.show()
summary_reg
"""),
("md", r"""
**What we found.** Daily volatility in the high-volatility regime (3.09%) is 2.3 times that of the low regime (1.35%), and the high regime covers the COVID crash and much of 2022. The low-volatility regime had the best average return (0.26% a day, 59% up days) against 0.01–0.09% in the other two. With only a handful of independent regime episodes these return differences are not statistically reliable, so we do not build a strategy on them; the stable fact is the volatility difference itself.
"""),
# ============================================================================ 11 SQL
("md", r"""
## 11. SQL analysis

What we do: load the long price table into an in-memory **SQLite** database (part of the Python standard library, so it works on Kaggle with no server) and answer reporting questions in SQL. The same queries live in `sql/*.sql` in the repository. Techniques: CTEs, `LAG`, `ROW_NUMBER`, `RANK`, moving-window `AVG`, running `MAX` and `SUM`, and a gaps-and-islands query. The test suite checks the SQL results against pandas.
"""),
("sql", ""),
("code", r"""
import sqlite3
con = sqlite3.connect(":memory:")
tbl = panel.rename(columns={"Date": "date", "Ticker": "ticker", "Open": "open", "High": "high", "Low": "low",
                            "Close": "close", "Adj Close": "adj_close", "Volume": "volume"})
tbl = tbl.assign(date=tbl["date"].dt.strftime("%Y-%m-%d"))
tbl[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]].to_sql("prices", con, index=False)
con.execute("CREATE INDEX idx_prices ON prices(ticker, date)")
q = lambda sql: pd.read_sql_query(sql, con)
print("SQLite", sqlite3.sqlite_version, "| rows in prices:", q("SELECT COUNT(*) AS n FROM prices")["n"][0])
"""),
("md", r"""
**11.1 Monthly performance and ranking** (CTE + `ROW_NUMBER` for month-end, `LAG` for month-over-month return, `RANK` across tickers).
"""),
("code", r"""
monthly = q(SQL_MONTHLY_PERFORMANCE)
monthly.to_csv(METRIC_DIR / "sql_monthly_performance.csv", index=False)
heat = monthly.pivot(index="ticker", columns="month", values="mom_return") * 100
fig, ax = plt.subplots(figsize=(14, 3.6))
lim = np.nanpercentile(np.abs(heat.values), 97)
sns.heatmap(heat, cmap=DIVERGING, center=0, vmin=-lim, vmax=lim, ax=ax, cbar_kws={"label": "Monthly return (%)", "shrink": 0.85},
            linewidths=1, linecolor="white")
ax.set_xticks(np.arange(0, heat.shape[1], 3) + 0.5, heat.columns[::3], rotation=45, ha="right")
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_title("Month-over-month returns (from SQL): 2022 is a wall of red")
fig.tight_layout(); save(fig, "12_monthly_returns_heatmap", FIG_DIR); plt.show()
wins = monthly[monthly.rank_in_month == 1].ticker.value_counts().rename("months_ranked_first")
wins.to_frame().T
"""),
("md", r"""
**11.2 Year-over-year summary** (`LAG` over yearly closes, best and worst day per year).
"""),
("code", r"""
yearly = q(SQL_YEARLY_SUMMARY)
yearly.to_csv(METRIC_DIR / "sql_yearly_summary.csv", index=False)
yearly.assign(**{c: yearly[c] * 100 for c in ["worst_day_return", "best_day_return", "yearly_return"]}).round(2)
"""),
("md", r"""
**11.3 Moving averages and drawdown** (windowed `AVG ... ROWS BETWEEN 19 PRECEDING AND CURRENT ROW`, running `MAX`). We verify the SQL against pandas, because silent off-by-one window errors are common.
"""),
("code", r"""
ma = q(SQL_MOVING_AVERAGES_DRAWDOWN)
ma["date"] = pd.to_datetime(ma["date"])
chk = ma[ma.ticker == "MSFT"].set_index("date")
assert np.allclose(chk["ma20"].dropna(), sma(prices["MSFT"], 20).dropna().values)
assert np.allclose(chk["drawdown"], dd["MSFT"].values)
print("SQL moving average and drawdown match pandas for MSFT.")
ma.assign(below_ma50=ma["adj_close"] < ma["ma50"]).groupby("ticker").agg(
    max_drawdown_pct=("drawdown", lambda s: s.min() * 100), share_days_below_ma50_pct=("below_ma50", lambda s: s.mean() * 100))
"""),
("md", r"""
**11.4 Volume spikes** (trailing average that excludes the current day, then `ROW_NUMBER` to keep the top 10 per ticker) and **11.5 running dollar volume plus longest winning streak** (gaps-and-islands: the difference between two `ROW_NUMBER`s is constant within a run of consecutive up days).
"""),
("code", r"""
spikes = q(SQL_VOLUME_SPIKES)
spikes.to_csv(METRIC_DIR / "sql_volume_spikes.csv", index=False)
top = spikes[spikes.spike_rank <= 3].assign(ret_pct=lambda d: d["ret"] * 100)[["ticker", "spike_rank", "date", "volume_ratio", "ret_pct"]]
display(top.round(2))
streaks = q(SQL_RUNNING_TOTAL_AND_STREAKS)
streaks.to_csv(METRIC_DIR / "sql_dollar_volume_streaks.csv", index=False)
streaks.assign(dollar_volume_year_bn=streaks["dollar_volume_year"] / 1e9,
               running_dollar_volume_bn=streaks["running_dollar_volume"] / 1e9)[
    ["ticker", "year", "dollar_volume_year_bn", "running_dollar_volume_bn", "longest_up_streak_days", "streak_start", "streak_end"]].round(1)
"""),
("md", r"""
**What we found.** The SQL layer reproduces the pandas numbers exactly (asserted above) and gives report-ready tables. TSLA was the best performer in 15 of the 37 ranked months. 2022 was negative for every stock (AAPL −26%, MSFT −28%, GOOG −39%, AMZN −50%, TSLA −65%). Many of the largest volume spikes fall on earnings days with big moves (for example AAPL +10.5% on 31 July 2020, AMZN −14.1% on 29 April 2022), consistent with §10.4.
"""),
# ============================================================================ 12-14 modelling
("md", r"""
## 12. Advanced analytics: evaluation protocol

Before any model, the rules:

| Rule | Implementation |
|---|---|
| No random split for time series | Development period = 2020-03-16 to 2021-12-31; **final test = 2022-01-03 to 2023-02-10** (279 trading days × 5 tickers = 1,395 predictions) |
| Hyperparameters never see the test period | Small grids compared with 4 expanding **TimeSeriesSplit**-style folds inside the development period only |
| Realistic re-training | **Walk-forward**: refit every 21 trading days on all data before the block, predict the block, move on |
| Preprocessing fitted on training data only | Scalers live inside scikit-learn pipelines and are refitted in every walk-forward step |
| No future information in features | All features shifted by one day; unit-tested |
| Compare with naive baselines | Zero-return (random walk), historical mean, majority class, yesterday's direction, training-mean volatility |
| Test significance | Diebold–Mariano test on squared errors (averaged per date) and binomial tests on accuracy |

The test period is a bear market (the equal-weight portfolio fell in 2022), while the development period is mostly a bull market. That makes it a demanding but realistic test: models must cope with a regime they were not trained on.
"""),
("md", r"""
## 13. Modeling

Modeling starts from the original project's models (§13.0–13.2), then extends them (§13.3–13.6).

### 13.0 The original notebooks, replayed step by step

Before any summary, each original notebook is run again **in full, in its original order**: every table, printed metric and chart that `RFR__.ipynb`, `LSTM_.ipynb`, `correlation_analysis.ipynb` and `SA_.ipynb` produced. Each step is shown in two settings next to each other:

* **Original:** the code as published, leaks included. This reproduces the numbers the original notebooks printed (they are shown next to the re-run as a check).
* **Fixed:** the same steps, same model, same grid, same charts, with only the leaks removed (inputs from the previous day, chronological split, time-ordered cross-validation, scaler fitted on training data only).

The code behind both settings is `rf_step_by_step` and `lstm_step_by_step` in `src/tfms/original.py` (toolkit above).

#### 13.0.1 `RFR__.ipynb`: Random Forest on AAPL

**Step 1. Load the data and inspect it** (`df.head()`, `df.info()`, missing values), exactly as the original.
"""),
("code", r"""
raw_aapl = pd.read_csv(DATA_DIR / "AAPL.csv")
STEP_GRID = None if not FAST else {"n_estimators": [100], "min_samples_leaf": [1, 10]}
t0 = time.time()
rf_steps = {s: rf_step_by_step(raw_aapl, s, seed=SEED, grid=STEP_GRID) for s in ("original", "fixed")}
rf_o, rf_f = rf_steps["original"], rf_steps["fixed"]
print(f"both settings run in {time.time() - t0:.0f}s")
print(f"rows: {rf_o['n_rows']} | missing values: {rf_o['n_missing']}")
print(rf_o["dtypes"].to_string())
rf_o["data_head"]
"""),
("md", r"""
**Step 2. Features, target and train/test split.** The original adds `date_ordinal`, keeps the same day's `Open, High, Low, Close, Volume` as inputs for that day's `Adj Close` and splits at random (`train_test_split(test_size=0.2, random_state=42)`). The fixed setting shifts the inputs by one day and keeps the last 20% of days as the test set.
"""),
("code", r"""
for s, r in rf_steps.items():
    split = f"test period {r['test_period'][0]} to {r['test_period'][1]}" if "test_period" in r else "random 80/20 split"
    print(f"[{s:8s}] X train {r['train_shape']} | X test {r['test_shape']} | {split}\n           features: {r['features']}")
print("\nOriginal setting, first rows of X:")
display(rf_o["X_head"])
print("Fixed setting, first rows of X (yesterday's values):")
display(rf_f["X_head"])
print("Training features, describe() (original setting):")
rf_o["train_describe"].round(2)
"""),
("md", r"""
**Step 3. Grid search** over the original grid (`n_estimators` 100/200/300 × `min_samples_leaf` 1/5/10, scored by MSE). Original: 5-fold `KFold` on shuffled rows; fixed: `TimeSeriesSplit(5)`, where each fold is validated only on days after its training days.
"""),
("code", r"""
for s, r in rf_steps.items():
    print(f"[{s}] best parameters: {r['best_params']}")
pd.concat({s: r["grid_table"].set_index(["param_n_estimators", "param_min_samples_leaf"])
           for s, r in rf_steps.items()}, axis=1).round(3)
"""),
("md", r"""
**Step 4. Test metrics** of the best model (MAE, MSE, RMSE, R², as printed by the original), plus the naive forecast "today's `Adj Close` = yesterday's" on the fixed test period, which the original did not have.
"""),
("code", r"""
rf_metrics = pd.DataFrame({"original (re-run)": rf_o["test_metrics"], "fixed": rf_f["test_metrics"],
                           "naive on fixed test period": rf_f["naive_test_metrics"]}).T
for name, m in rf_metrics.iterrows():
    print(f"{name:28s} MAE {m['MAE']:.4f} | MSE {m['MSE']:.4f} | RMSE {m['RMSE']:.4f} | R² {m['R2']:.4f}")
rf_metrics.round(4)
"""),
("md", r"""
**Step 5. Actual vs predicted scatter and residuals** (the original drew the scatter with a red 45° line, and a residual histogram).
"""),
("code", r"""
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
for j, (s, r) in enumerate(rf_steps.items()):
    ax = axes[0, j]
    ax.scatter(r["y_test"], r["y_pred"], s=14, alpha=0.6, color=HIGHLIGHT, edgecolor="white", linewidth=0.3)
    lo, hi = min(r["y_test"].min(), r["y_pred"].min()), max(r["y_test"].max(), r["y_pred"].max())
    ax.plot([lo, hi], [lo, hi], color=PALETTE[7], lw=1.5, label="perfect prediction")
    ax.set_xlabel("Actual Adj Close (USD)"); ax.set_ylabel("Predicted Adj Close (USD)")
    ax.set_title(f"{s.capitalize()}: actual vs predicted, R² = {r['test_metrics']['R2']:.4f}")
    ax.legend(loc="upper left")
    ax = axes[1, j]
    ax.hist(r["residuals"], bins=30, color=HIGHLIGHT, edgecolor="white")
    ax.axvline(0, color="#191919", lw=0.8)
    ax.set_xlabel("Residual = actual − predicted (USD)"); ax.set_ylabel("Number of test days")
    ax.set_title(f"{s.capitalize()}: residuals, mean {r['residuals'].mean():+.2f}, std {r['residuals'].std():.2f}")
fig.suptitle("RFR__.ipynb on AAPL: the original's near-perfect fit comes from same-day inputs", y=1.0)
fig.tight_layout(); save(fig, "13a_rf_step_scatter_residuals", FIG_DIR); plt.show()
"""),
("md", r"""
**Step 6. Cross-validation and overfitting check**: R² per fold (`cross_val_score`) and training vs test R²/MSE, as in the original.
"""),
("code", r"""
for s, r in rf_steps.items():
    print(f"[{s}] CV R² per fold: {np.round(r['cv_fold_r2'], 4)} | mean {r['cv_fold_r2'].mean():.4f} ± {r['cv_fold_r2'].std():.4f}")
pd.concat({s: r["train_vs_test"] for s, r in rf_steps.items()}, axis=1).round(4)
"""),
("md", r"""
**Step 7. "Tomorrow's" price and the more regularised model** (`min_samples_leaf=10`), the last cells of the original. The original copied the last row and changed only the date, so its "tomorrow" input still contained the last day's `Close`; it printed **150.89**, which the re-run below reproduces. The fixed setting forecasts the next trading day from the last day's values.
"""),
("code", r"""
next_rows = []
for s, r in rf_steps.items():
    next_rows.append({"setting": s, "forecast_for": r["next_day_date"], "best_model": round(r["next_day_pred"], 2),
                      "min_samples_leaf_10": round(r["next_day_pred_tuned"], 2),
                      "last_adj_close_2023_02_10": round(r["last_adj_close"], 2),
                      "msl10_test_r2": round(r["tuned_metrics"]["R2"], 4), "msl10_test_mae": round(r["tuned_metrics"]["MAE"], 4)})
next_df = pd.DataFrame(next_rows).set_index("setting")
print(f"Original notebook printed: {ORIGINAL_REPORTED['rf_aapl_next_day_pred']} | re-run: {rf_o['next_day_pred']:.2f}")
print(f"Original setting forecasts for {rf_o['next_day_date']}, a Saturday (date + 1 day, no trading calendar).")
display(next_df)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (s, r) in zip(axes, rf_steps.items()):
    ax.scatter(r["y_test"], r["y_pred_tuned"], s=14, alpha=0.6, color=PALETTE[2], edgecolor="white", linewidth=0.3)
    lo, hi = r["y_test"].min(), r["y_test"].max()
    ax.plot([lo, hi], [lo, hi], color=PALETTE[7], lw=1.5)
    ax.set_xlabel("Actual Adj Close (USD)"); ax.set_ylabel("Predicted (min_samples_leaf=10)")
    ax.set_title(f"{s.capitalize()}: min_samples_leaf=10, R² = {r['tuned_metrics']['R2']:.4f}")
fig.tight_layout(); save(fig, "13a_rf_step_tuned", FIG_DIR); plt.show()
"""),
("md", r"""
**What the replay shows (RFR).** The original setting reproduces the original notebook exactly (best parameters `min_samples_leaf=1, n_estimators=300`, test R² ≈ 0.9997, cross-validation R² of 1.0 on every fold, next-day forecast 150.89). Every one of those numbers depends on the same day's `Close` being an input. With the same steps and only the leak removed, test R² falls to about 0.90, the time-ordered folds range from negative to 0.92, the training R² (0.996) is far above the test R² (overfitting the original could not see), and the naive "yesterday's price" forecast is better on MAE and R². The next-day forecast of the original was for a Saturday.

#### 13.0.2 `LSTM_.ipynb`: LSTM on GOOG

**Steps 1–3. Prepare the sequences, build and train the model** (2 × LSTM(50) + Dense(1), Adam, MSE, lookback 1, 100 epochs, batch 32). The original `prepare_stock_data` fitted the `MinMaxScaler` on the whole series, including the test period; the fixed setting fits it on the training 80% only and keeps every test day.
"""),
("code", r"""
import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
LSTM_OK = True
try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras  # noqa: F401  (TensorFlow backend, pre-installed on Kaggle)
except Exception as exc:
    LSTM_OK = False
    print(f"keras/tensorflow not available ({exc.__class__.__name__}): the LSTM is skipped")
raw_goog = pd.read_csv(DATA_DIR / "GOOG.csv")
lstm_steps = {}
if LSTM_OK:
    t0 = time.time()
    lstm_steps = {s: lstm_step_by_step(raw_goog, s, epochs=10 if FAST else 100, seed=SEED) for s in ("original", "fixed")}
    rep = ORIGINAL_REPORTED["lstm_goog"]
    print(f"both settings trained in {time.time() - t0:.0f}s")
    for s, r in lstm_steps.items():
        print(f"[{s:8s}] X_train {r['X_train_shape']} | X_test {r['X_test_shape']}")
    print(f"[reported] X_train {rep['X_train_shape']} | X_test {rep['X_test_shape']}")
    print("\nModel summary (identical in both settings):")
    print(lstm_steps["original"]["model_summary"])
else:
    print("keras/tensorflow not available: the LSTM replay is skipped")
"""),
("md", r"""
**Steps 4–5. Training loss and the fit on the scaled test data** (the original plotted the loss per epoch and a scatter of scaled actual vs predicted values with R²).
"""),
("code", r"""
if lstm_steps:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for s, r in lstm_steps.items():
        axes[0].plot(np.arange(1, len(r["loss_history"]) + 1), r["loss_history"], lw=2, zorder=3 if s == "original" else 2,
                     color=NEUTRAL if s == "original" else HIGHLIGHT, ls="--" if s == "original" else "-", label=s)
    axes[0].set_yscale("log"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Training loss (MSE, scaled)")
    axes[0].set_title("Training loss"); axes[0].legend()
    for ax, (s, r) in zip(axes[1:], lstm_steps.items()):
        ax.scatter(r["y_test_scaled"], r["test_pred_scaled"], s=14, alpha=0.6, color=HIGHLIGHT, edgecolor="white", linewidth=0.3)
        lo, hi = r["y_test_scaled"].min(), r["y_test_scaled"].max()
        ax.plot([lo, hi], [lo, hi], color=PALETTE[7], lw=1.5)
        ax.set_xlabel("Actual (scaled)"); ax.set_ylabel("Predicted (scaled)")
        ax.set_title(f"{s.capitalize()}: scaled test data, R² = {r['r2_scaled']:.4f}")
    fig.tight_layout(); save(fig, "13a_lstm_step_loss_scaled", FIG_DIR); plt.show()
"""),
("md", r"""
**Step 6. Predictions before and after inverse scaling** (first five values, as printed by the original), then **step 7, train and test metrics** next to the numbers the original notebook printed.
"""),
("code", r"""
if lstm_steps:
    heads = pd.DataFrame({f"{s}: {k}": r[k] for s, r in lstm_steps.items()
                          for k in ("test_pred_scaled_head", "test_pred_head")})
    heads.index.name = "first test days"
    display(heads.round(4))
    rep = ORIGINAL_REPORTED["lstm_goog"]
    rows = {"original, as reported in 2024": {f"{p}_{m}": rep[f"{p}_{m.lower()}"] for p in ("train", "test") for m in ("MAE", "MSE", "RMSE", "R2")}}
    for s, r in lstm_steps.items():
        rows[f"{s} (re-run)"] = {f"{p}_{m}": r[f"{p}_metrics"][m] for p in ("train", "test") for m in ("MAE", "MSE", "RMSE", "R2")}
    rows["naive 'tomorrow = today' (fixed test days)"] = {f"test_{m}": lstm_steps["fixed"]["naive_test_metrics"][m] for m in ("MAE", "MSE", "RMSE", "R2")}
    lstm_metrics = pd.DataFrame(rows).T
    lstm_metrics["test_MAPE_pct"] = [np.nan] + [r["test_mape_pct"] for r in lstm_steps.values()] + [lstm_steps["fixed"]["naive_mape_pct"]]
    lstm_metrics.to_csv(METRIC_DIR / "lstm_goog_step_by_step.csv")
    display(lstm_metrics.round(4))
"""),
("md", r"""
**Steps 8–9. Actual vs predicted prices on the test period, and the next-day forecast.**
"""),
("code", r"""
if lstm_steps:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, (s, r) in zip(axes, lstm_steps.items()):
        d = pd.to_datetime(r["test_dates"])
        ax.plot(d, r["y_test"], color=NEUTRAL, lw=1.8, label="Actual Close")
        ax.plot(d, r["test_pred"], color=HIGHLIGHT, lw=1.8, label="LSTM prediction")
        ax.set_title(f"{s.capitalize()}: GOOG test period, MAE {r['test_metrics']['MAE']:.2f} USD")
        ax.set_ylabel("USD"); ax.legend(loc="upper right")
    fig.tight_layout(); save(fig, "13a_lstm_step_actual_vs_pred", FIG_DIR); plt.show()
    for s, r in lstm_steps.items():
        print(f"[{s:8s}] next-day forecast from {r['next_day_input_date']}: {r['next_day_pred']:.2f} USD")
    print(f"[reported] next-day forecast: {ORIGINAL_REPORTED['lstm_goog']['next_day_pred']} USD | "
          f"last Close in the data ({pd.to_datetime(raw_goog['Date']).iloc[-1].date()}): {raw_goog['Close'].iloc[-1]:.2f}")
"""),
("md", r"""
**What the replay shows (LSTM).** The original data preparation is reproduced exactly (the same shapes, 625 training and 155 test sequences). The re-run's metrics are close to the published ones but not identical (TensorFlow training is not bit-for-bit reproducible). Two details of the original matter. First, its "next-day" forecast (`model.predict(X_test[-1:])`) used the price of 8 February 2023 as input, because the sequence builder dropped the last days of the data, so it was a forecast for 9 February, not for the day after the data ended (10 February). The fixed setting forecasts 13 February from the 10 February close. Second, R² of 0.93 on prices looks strong, but the naive "tomorrow = today" forecast reaches a similar R² and a lower MAPE on the same days. The fix of the scaler changes little here; the main problem is that a one-day lookback on a price level learns to copy yesterday's price. §13.2 runs the corrected LSTM on all five tickers with three seeds.

#### 13.0.3 `correlation_analysis.ipynb`

**As published:** one "tomorrow" forecast per method and ticker, typed into a table by hand, a scatter of each method against the actual close, and Pearson correlations.
"""),
("code", r"""
display(ORIGINAL_CORRELATION_TABLE)
orig_corr = original_correlations()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ax, m in zip(axes, ["RFR", "LSTM", "SA"]):
    ax.scatter(ORIGINAL_CORRELATION_TABLE[m], ORIGINAL_CORRELATION_TABLE["Actual Close"], s=60, color=HIGHLIGHT, edgecolor="white")
    for _, row in ORIGINAL_CORRELATION_TABLE.iterrows():
        ax.annotate(row["Company"], (row[m], row["Actual Close"]), xytext=(6, -12 if row["Company"] == "GOOG" else 4),
                    textcoords="offset points", fontsize=9)
    ax.set_xlabel(m); ax.set_ylabel("Actual Close (USD)")
    ax.set_title(f"{m} vs Actual Close: r = {orig_corr[m]:.3f}")
fig.tight_layout(); save(fig, "13a_original_correlation", FIG_DIR); plt.show()
print("Pearson correlation with the actual close (n = 5), as printed by the original:")
print(orig_corr.round(5).to_string())
"""),
("md", r"""
**Why this cannot rank the methods.** With five points that are five different stocks, the correlation mostly measures that MSFT costs about 270 USD and AMZN about 100 USD. A forecast that knows nothing about tomorrow, each stock's last close in the data (10 February 2023), gets the same score:
"""),
("code", r"""
last_close = pd.Series({t: load_prices(t, DATA_DIR)["Close"].iloc[-1] for t in ORIGINAL_CORRELATION_TABLE["Company"]})
corr_check = ORIGINAL_CORRELATION_TABLE.set_index("Company").assign(naive_last_close=last_close)
check = pd.Series({m: corr_check[m].corr(corr_check["Actual Close"]) for m in ["RFR", "LSTM", "naive_last_close"]})
abs_err = (corr_check[["RFR", "LSTM", "naive_last_close"]].sub(corr_check["Actual Close"], axis=0).abs().mean())
pd.DataFrame({"pearson_r_n5": check, "mean_abs_error_usd": abs_err}).round(4)
"""),
("md", r"""
The naive "last close" correlates with the actual close as strongly as either model (r ≈ 0.999) and has a lower average error than both, so the original comparison cannot separate a useful model from no model. §13.2 redoes the analysis over all 157 test days per ticker, on prices and on daily changes.
"""),
("md", r"""
### 13.1 Audit of the original Random Forest on all five tickers (Q4)

The replay above showed the leak on AAPL. Here the original setup is run on all five tickers and the leaks are removed one at a time.
"""),
("code", r"""
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

def original_setup(px, shuffle, drop_same_day=False):
    d = px.reset_index()
    d["date_ordinal"] = d["Date"].map(pd.Timestamp.toordinal)
    cols = ["Open", "High", "Low", "Close", "Volume", "date_ordinal"]
    if drop_same_day:
        # honest version of the same idea: only yesterday's values may be used
        d[["Open", "High", "Low", "Close", "Volume"]] = d[["Open", "High", "Low", "Close", "Volume"]].shift(1)
        d = d.dropna()
    X, y = d[cols], d["Adj Close"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=shuffle)
    m = RandomForestRegressor(n_estimators=100 if FAST else 300, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    pred = m.predict(X_te)
    naive = X_te["Close"].values * (y_tr / X_tr["Close"]).mean() if drop_same_day else None
    return r2(y_te, pred), (r2(y_te, naive) if naive is not None else np.nan)

leak = []
for t in TICKERS:
    px = load_prices(t, DATA_DIR)
    a, _ = original_setup(px, shuffle=True)
    b, _ = original_setup(px, shuffle=False)
    c_, n_ = original_setup(px, shuffle=False, drop_same_day=True)
    leak.append({"ticker": t, "original_random_split_r2": a, "same_features_time_split_r2": b,
                 "lagged_features_time_split_r2": c_, "naive_yesterday_close_r2": n_})
leak = pd.DataFrame(leak).set_index("ticker")
leak.to_csv(METRIC_DIR / "leakage_audit.csv")
leak
"""),
("code", r"""
fig, ax = plt.subplots(figsize=(11, 4.6))
cols = ["original_random_split_r2", "same_features_time_split_r2", "lagged_features_time_split_r2", "naive_yesterday_close_r2"]
labels = ["Original: same-day Close + random split", "Same-day Close, time split", "Yesterday's values only, time split", "Naive: yesterday's close"]
colors_ = [PALETTE[7], PALETTE[1], HIGHLIGHT, NEUTRAL]
x = np.arange(len(TICKERS)); wdt = 0.2
for i, (c, l, col) in enumerate(zip(cols, labels, colors_)):
    ax.bar(x + (i - 1.5) * wdt, leak[c], width=wdt - 0.02, color=col, label=l)
ax.set_xticks(x, TICKERS); ax.set_ylabel("R² of the price level on held-out data")
ax.set_ylim(0, 1.05)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9.5, ncol=4)
ax.set_title("R² ≈ 1.0 needs same-day information; with only past data the model loses to 'yesterday's close'")
fig.tight_layout(); save(fig, "13_leakage_audit", FIG_DIR); plt.show()
"""),
("md", r"""
**What we found (Q4).** The original setup reproduces the reported R² of 0.9997–0.9999. The leak is not only the random split: the feature `Close` of the same day is almost identical to the target `Adj Close`, so even with a chronological split the R² stays at 0.97–0.998. Once only *yesterday's* values are allowed, the Random Forest's R² falls to 0.65–0.93 and is **below the one-line naive rule "tomorrow = yesterday's close" for every ticker** (naive R² 0.87–0.98). Trees also cannot predict prices outside the range they were trained on, which hurts most when a stock trends (GOOG: 0.65 vs 0.93 naive).

**Lesson.** A high R² on price levels proves nothing; the naive random walk already achieves it.
"""),
("md", r"""
### 13.2 The original models, corrected: Random Forest, LSTM and correlation analysis (Q4)

What we do: re-run the original models with their original settings and only the leaks fixed (see the table in §1), on all five tickers, on the same chronological 80/20 split the original LSTM used (test period 29 June 2022 – 10 February 2023, 157 trading days per ticker).

* **Random Forest (original target):** previous day's Open, High, Low, Close, Volume → today's `Adj Close`; original grid searched with `TimeSeriesSplit(5)`.
* **Random Forest (return target):** same model, inputs and grid, but predicting today's return, then converted back to a price. Trees cannot extrapolate price levels, but returns stay in a stable range.
* **LSTM:** original architecture and training settings; MinMaxScaler fitted on the training 80% only.
* **Naive:** tomorrow's price = today's price, the benchmark the original notebooks did not have.

Then the original **correlation analysis** is redone: instead of five numbers, correlation between forecast and actual over all test days, both on **prices** (what the original measured) and on **daily changes** (what a forecast must get right).
"""),
("code", r"""
import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
LSTM_OK = True
try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras  # noqa: F401  (TensorFlow backend, pre-installed on Kaggle)
except Exception as exc:
    LSTM_OK = False
    print(f"keras/tensorflow not available ({exc.__class__.__name__}): the LSTM is skipped")

LSTM_SEEDS = [SEED] if FAST else [SEED, 7, 2024]
t0 = time.time()
orig_rows, orig_preds, orig_params, lstm_seed_rows = [], {}, {}, []
for t in TICKERS:
    px = load_prices(t, DATA_DIR)
    rf_p, bp_p = run_original_rf(px, "price", seed=SEED, grid=None if not FAST else {"n_estimators": [100], "min_samples_leaf": [1, 10]})
    rf_r, bp_r = run_original_rf(px, "return", seed=SEED, grid=None if not FAST else {"n_estimators": [100], "min_samples_leaf": [1, 10]})
    orig_params[t] = {"rf_price": bp_p, "rf_return": bp_r}
    runs = {"naive_yesterday_adj_close": rf_p.assign(pred=rf_p["prev"]),
            "rf_original_target_fixed": rf_p, "rf_return_target": rf_r}
    if LSTM_OK:
        # neural-network training depends on the random seed, so the LSTM is trained with several seeds
        for k, s in enumerate(LSTM_SEEDS):
            d = run_original_lstm(px, "Close", epochs=10 if FAST else 100, seed=s)
            lstm_seed_rows.append({"ticker": t, "seed": s, **price_forecast_metrics(d["actual"], d["pred"], d["prev"])})
            if k == 0:
                runs["lstm_original_fixed"] = d
        runs["naive_yesterday_close"] = naive_forecast(px, "Close")
    for name, d in runs.items():
        orig_preds[(t, name)] = d
        base = runs["naive_yesterday_close" if name == "lstm_original_fixed" else "naive_yesterday_adj_close"]
        dm_stat, dm_p = (np.nan, np.nan) if name.startswith("naive") else diebold_mariano(
            d["actual"] - d["pred"], base["actual"] - base["pred"])
        orig_rows.append({"ticker": t, "model": name, "test_days": len(d), "test_start": d.index.min().date(),
                          **price_forecast_metrics(d["actual"], d["pred"], d["prev"]),
                          "dm_stat_vs_naive": dm_stat, "dm_p_vs_naive": dm_p})
orig = pd.DataFrame(orig_rows)
orig.to_csv(METRIC_DIR / "original_models_fixed.csv", index=False)
print(f"done in {time.time() - t0:.0f}s | selected Random Forest parameters: {orig_params}")
orig_avg = orig.groupby("model")[["mae", "mape_pct", "r2_price", "corr_price", "corr_return", "direction_acc_pct"]].mean()
orig_avg.sort_values("mape_pct")
"""),
("code", r"""
order = ["naive_yesterday_adj_close", "lstm_original_fixed", "rf_return_target", "rf_original_target_fixed"]
order = [m for m in order if m in set(orig["model"])]
labels = {"naive_yesterday_close": "Naive (Close)", "lstm_original_fixed": "LSTM, original, fixed",
          "naive_yesterday_adj_close": "Naive (Adj Close)", "rf_return_target": "RF, return target",
          "rf_original_target_fixed": "RF, original target, fixed"}
colors_o = dict(zip(order, [NEUTRAL, HIGHLIGHT, PALETTE[2], PALETTE[1]]))
labels["naive_yesterday_adj_close"] = "Naive: tomorrow = today"
piv = orig.pivot(index="ticker", columns="model", values="mape_pct")[order]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(TICKERS)); wdt = 0.8 / len(order)
for i, m in enumerate(order):
    axes[0].bar(x + (i - (len(order) - 1) / 2) * wdt, piv[m], width=wdt - 0.02, color=colors_o[m], label=labels[m])
axes[0].set_xticks(x, TICKERS); axes[0].set_ylabel("Next-day price MAPE (%), lower is better")
axes[0].legend(ncol=2, fontsize=9, loc="upper left"); axes[0].set_ylim(0, piv.values.max() * 1.25)
axes[0].set_title("Original models, fixed: none beats 'tomorrow = today'")
corr_plot = orig_avg.loc[order, ["corr_price", "corr_return"]]
y = np.arange(len(order))
axes[1].barh(y - 0.18, corr_plot["corr_price"], height=0.34, color=MUTED, label="Correlation of prices (original metric)")
axes[1].barh(y + 0.18, corr_plot["corr_return"], height=0.34, color=HIGHLIGHT, label="Correlation of daily changes")
axes[1].set_yticks(y, [labels[m] for m in order]); axes[1].invert_yaxis(); axes[1].set_xlim(-0.2, 1.05)
axes[1].axvline(0, color="#191919", lw=0.8); axes[1].legend(fontsize=8.5, loc="lower right")
axes[1].set_title("Correlation analysis redone (mean of 5 tickers)")
fig.tight_layout(); save(fig, "13b_original_models_fixed", FIG_DIR); plt.show()
orig.pivot(index="ticker", columns="model", values="mape_pct").round(3)
"""),
("md", r"""
**Is the gap to naive real, and is the LSTM result just one lucky or unlucky seed?** Two checks: a Diebold–Mariano test of each model's squared price errors against the naive forecast, per ticker (157 days each), and the LSTM re-trained with three random seeds.
"""),
("code", r"""
dm_view = orig.dropna(subset=["dm_p_vs_naive"]).pivot(index="ticker", columns="model", values="dm_p_vs_naive")
worse = orig.dropna(subset=["dm_p_vs_naive"]).assign(sig_worse=lambda d: (d["dm_stat_vs_naive"] > 0) & (d["dm_p_vs_naive"] < 0.05),
                                                     sig_better=lambda d: (d["dm_stat_vs_naive"] < 0) & (d["dm_p_vs_naive"] < 0.05))
print("Tickers where the model is significantly worse / better than naive (DM, 5%):")
print(worse.groupby("model")[["sig_worse", "sig_better"]].sum().astype(int).to_string())
if lstm_seed_rows:
    lstm_seeds = pd.DataFrame(lstm_seed_rows)
    lstm_seeds.to_csv(METRIC_DIR / "lstm_seed_robustness.csv", index=False)
    naive_mape = orig[orig["model"] == "naive_yesterday_close"].set_index("ticker")["mape_pct"]
    seed_view = lstm_seeds.pivot(index="ticker", columns="seed", values="mape_pct")
    seed_view["naive"] = naive_mape
    print(f"\nLSTM MAPE by seed (%), {len(LSTM_SEEDS)} seed(s); runs beating naive: "
          f"{int((seed_view[LSTM_SEEDS].lt(naive_mape, axis=0)).sum().sum())} of {seed_view[LSTM_SEEDS].size}")
    display(seed_view.round(3))
dm_view.round(4)
"""),
("md", r"""
**What the checks add.**

* **Random Forest, original target:** significantly worse than naive (Diebold–Mariano, 5%) on 4 of 5 tickers, AAPL borderline (p = 0.053). This failure is real, not noise.
* **Random Forest, return target:** significantly worse on GOOG and TSLA; on AAPL, AMZN and MSFT the difference from naive is not significant.
* **LSTM:** averaged over the five tickers, every seed is worse than naive (reference machine: 2.13% for all three seeds; Kaggle CPU: 2.12–2.18% vs 2.09%). Per ticker the picture is noise: on the reference machine all 15 ticker × seed runs were above naive, on Kaggle 3 of 15 were below it (all on AAPL), and on neither machine does any ticker show a significant difference (DM p ≥ 0.08). TensorFlow training is not bit-for-bit reproducible across machines, so per-ticker rankings can flip. The fair conclusion is not "the LSTM is much worse" but "the LSTM is statistically indistinguishable from copying yesterday's price", which is what a one-day lookback on a price level learns.
"""),
("md", r"""
**What we found (Q4).** Once the leaks are fixed, none of the original models beats the naive "tomorrow = today" forecast on any of the five tickers (average MAPE over 157 test days per ticker; the significance checks are in the next two cells):

* **Random Forest, original target:** 2.72% vs 2.09% for naive, worse on every ticker. Predicting a price *level* with trees fails when prices leave the training range.
* **Random Forest, same model and grid but predicting the return:** 2.21%, much closer, but still worse than naive on every ticker. Changing the target is the single most useful fix to the original design.
* **LSTM, original architecture:** 2.13% vs 2.09% on average (seed 42; the Kaggle CPU run gives 2.12% because TensorFlow training is not bit-for-bit reproducible across machines). The per-ticker gaps are small and not significant (next cells). With a lookback of one day it essentially learns to repeat yesterday's price.
* **Correlation analysis:** on prices, every method including naive scores 0.96–0.97, so the original correlation metric cannot tell a useful model from a copy of yesterday's price. On daily *changes* the LSTM reaches 0.11 and the Random Forest about 0; the LSTM's small positive correlation did not turn into a better direction hit rate (48.4%, below the 51.6% share of down days that the naive forecast implicitly "predicts"). The naive forecast predicts no change, so its change-correlation is 0 by construction.

**Lesson.** The original pipeline's ideas (tree ensembles, an LSTM, comparing methods by correlation) are reasonable, but price-level targets and price-level metrics hide whether a model has any skill. The extensions below therefore forecast returns, pool all tickers, add technical indicators and test every model against the random walk.
"""),
("md", r"""
### 13.3 Extension: pooled next-day return regression (Q5)

Models: naive zero return (random walk), historical mean (random walk with drift), Linear Regression, Ridge, Random Forest, XGBoost and LightGBM, all pooled across the five tickers with the 30 features of §9. Hyperparameters are selected on the development period (log below), then each model runs the walk-forward test.
"""),
("code", r"""
t0 = time.time()
reg_table, reg_preds, reg_params, reg_log = run_return_regression(feat, cfg)
reg_table.to_csv(METRIC_DIR / "return_regression.csv")
reg_log.to_csv(METRIC_DIR / "tuning_log_regression.csv", index=False)
print(f"done in {time.time() - t0:.0f}s | selected hyperparameters: {reg_params}")
reg_table
"""),
("code", r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
order = reg_table.sort_values("mae_pct").index
cols_ = [NEUTRAL if m.startswith(("naive", "historical")) else HIGHLIGHT for m in order]
axes[0].barh(order, reg_table.loc[order, "mae_pct"], color=cols_)
base = reg_table.loc["naive_zero_return", "mae_pct"]
axes[0].axvline(base, color="#191919", ls="--", lw=1)
axes[0].set_xlim(base * 0.97, reg_table["mae_pct"].max() * 1.01)
axes[0].set_xlabel("Mean absolute error of daily return (%), lower is better")
axes[0].set_title("No model beats the random walk"); axes[0].invert_yaxis()
for i, m in enumerate(order):
    p = reg_table.loc[m].get("dm_p_vs_naive", np.nan)
    axes[0].text(reg_table.loc[m, "mae_pct"], i, f"  {reg_table.loc[m, 'mae_pct']:.3f}" + ("" if pd.isna(p) else f"  (DM p={p:.2f})"),
                 va="center", fontsize=8.5)
axes[1].barh(order, reg_table.loc[order, "direction_acc_pct"], color=cols_)
axes[1].axvline(50, color="#191919", ls="--", lw=1)
axes[1].set_xlim(40, 60); axes[1].invert_yaxis()
axes[1].set_xlabel("Directional accuracy (%) of the predicted return sign")
axes[1].set_title("Sign of the forecast is right about half the time")
fig.tight_layout(); save(fig, "14_return_regression", FIG_DIR); plt.show()
"""),
("md", r"""
**What we found (Q5, regression).** Every model has a *higher* error than the zero-return random walk, and every model has a negative out-of-sample R² on returns. Diebold–Mariano tests (negative = better than naive) are all positive; the linear models are significantly worse at the 5% level, and the tree ensembles are statistically indistinguishable from the naive forecast at best. Directional accuracy of the forecast sign stays near 50%. These results match the weak-form efficient-market view for very liquid large caps and the autocorrelation evidence in §10.5.
"""),
("md", r"""
### 13.4 Extension: next-day direction classification (Q5)

Models: majority class of the training window, "same direction as yesterday", Logistic Regression, Random Forest, XGBoost and LightGBM. Metrics: accuracy, precision, recall and F1 for the "up" class, macro F1, ROC AUC and Brier score. Binomial tests check whether accuracy beats a coin flip.
"""),
("code", r"""
t0 = time.time()
clf_table, clf_preds, clf_params, clf_log, base_rate = run_direction_classification(feat, cfg)
clf_table.to_csv(METRIC_DIR / "direction_classification.csv")
clf_log.to_csv(METRIC_DIR / "tuning_log_classification.csv", index=False)
test_up = feat.loc[feat.Date >= cfg.test_start, "target_up"].mean()
print(f"done in {time.time() - t0:.0f}s | selected hyperparameters: {clf_params}")
print(f"Share of up days: development {base_rate:.1%} vs test {test_up:.1%}")
clf_table
"""),
("code", r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
order = list(clf_table.index)
cols_ = [NEUTRAL if m in ("majority_class", "previous_direction") else HIGHLIGHT for m in order]
axes[0].barh(order, clf_table["accuracy_pct"], color=cols_); axes[0].axvline(50, color="#191919", ls="--", lw=1)
axes[0].set_xlim(40, 60); axes[0].set_title("Accuracy (%)"); axes[0].invert_yaxis()
axes[1].barh(order, clf_table["roc_auc"], color=cols_); axes[1].axvline(0.5, color="#191919", ls="--", lw=1)
axes[1].set_xlim(0.4, 0.6); axes[1].set_title("ROC AUC"); axes[1].invert_yaxis(); axes[1].set_yticklabels([])
axes[2].barh(order, clf_table["predicted_up_share_pct"], color=cols_)
axes[2].axvline(test_up * 100, color=PALETTE[7], ls="--", lw=1.2)
axes[2].text(test_up * 100, len(order) - 0.4, f" actual up days {test_up:.0%}", color="#191919", fontsize=9)
axes[2].set_title("Share of days predicted 'up' (%)"); axes[2].invert_yaxis(); axes[2].set_yticklabels([])
fig.suptitle("Direction classifiers vs baselines on the 2022–2023 test period", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(); save(fig, "15_direction_classification", FIG_DIR); plt.show()
"""),
("md", r"""
**What we found (Q5, classification).** No ML classifier beats a coin flip: accuracy is 46–47% and ROC AUC 0.465–0.470, *below* 0.5. The reason is visible in the right panel: the models learned from a development period in which 55.5% of days were up and kept predicting "up" on 79–88% of test days, while only 48.2% of test days were actually up. The rule-based "same direction as yesterday" baseline reached 52.3% (one-sided binomial p = 0.043 against 50%), but that is one of six models compared, it fails a Bonferroni correction (0.05 / 6 ≈ 0.008), and it contradicts the negative autocorrelation seen in-sample, so we treat it as noise. In short, the price-based features carried no stable directional information, and what the ML models learned was the bull-market base rate, which then reversed.
"""),
("md", r"""
### 13.5 Extension: next-day volatility forecasting (Q6)

Because §10.5 showed that the *size* of daily moves is persistent, we forecast the absolute next-day return. Benchmarks: the training-window mean (constant forecast), a scaled 20-day rolling standard deviation and a **GARCH(1,1)** per ticker, the textbook volatility model (fitted by maximum likelihood on each expanding window, `src/tfms/garch.py`; the forecast of σ is turned into an expected absolute return with σ·√(2/π)). Models: a HAR-style linear regression on absolute returns at daily, weekly and monthly horizons plus range measures, and LightGBM on all features.
"""),
("code", r"""
t0 = time.time()
vol_table, vol_preds = run_volatility_forecast(feat, cfg)
vol_table.to_csv(METRIC_DIR / "volatility_forecast.csv")
print(f"done in {time.time() - t0:.0f}s")
vol_table
"""),
("code", r"""
best_vol = vol_table["rmse_pct"].idxmin()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
p = vol_preds[best_vol]
ew_act = p.groupby("Date")["target_absret"].mean().rolling(5).mean() * 100
ew_hat = p.groupby("Date")["pred"].mean().rolling(5).mean() * 100
ew_base = vol_preds["train_mean_absret"].groupby("Date")["pred"].mean().rolling(5).mean() * 100
axes[0].plot(ew_act.index, ew_act, color="#191919", lw=1.4, label="Realised |return| (5-day avg)")
axes[0].plot(ew_hat.index, ew_hat, color=HIGHLIGHT, lw=1.8, label=f"Forecast: {best_vol}")
axes[0].plot(ew_base.index, ew_base, color=NEUTRAL, lw=1.4, ls="--", label="Forecast: training mean")
axes[0].set_ylabel("Average absolute daily return across tickers (%)"); axes[0].legend(loc="upper left", fontsize=9)
axes[0].set_title("Volatility forecasts track realised volatility")
order = vol_table.sort_values("r2").index
axes[1].barh(order, vol_table.loc[order, "r2"], color=[NEUTRAL if "train_mean" in m else MUTED if m in ("garch_1_1", "rolling_20d_volatility") else HIGHLIGHT for m in order])
axes[1].axvline(0, color="#191919", lw=0.8)
axes[1].set_xlabel("Out-of-sample R² of |return|"); axes[1].set_title("Explained variance, test period")
for i, m in enumerate(order):
    axes[1].text(max(vol_table.loc[m, "r2"], 0), i, f"  {vol_table.loc[m, 'r2']:.3f}", va="center", fontsize=9)
fig.tight_layout(); save(fig, "17_volatility_forecast", FIG_DIR); plt.show()
"""),
("md", r"""
**What we found (Q6).** Volatility *is* forecastable. The HAR-style linear model explains 8.1% of the variance of next-day absolute returns out of sample (R² 0.081, correlation 0.30), against −0.036 for the constant training-mean forecast and 0.042 for the scaled 20-day rolling volatility. It lowers RMSE from 2.06% to 1.94% and the Diebold–Mariano test is significant (stat −3.32, p = 0.001). 8% sounds small, but the target is a single day's absolute return, which is extremely noisy; what matters is that the forecast follows the large swings in risk seen in the chart. LightGBM on all 30 features does about as well (R² 0.080) as the six-feature linear model, so the extra complexity buys nothing here.

**Against GARCH.** The per-ticker GARCH(1,1) also beats the constant forecast (R² 0.037, DM p = 0.041) and finds the usual near-unit persistence (α + β between 0.94 and 1.00 across refits), but the pooled HAR-style model beats GARCH (RMSE 1.944% vs 1.990%, DM p = 0.001), and so does LightGBM; the simple 20-day rolling volatility is statistically level with GARCH (p = 0.71). The likely reason: HAR adds intraday range and market-wide volatility, and pools five stocks, while each GARCH sees only one stock's close-to-close returns.
"""),
("md", r"""
### 13.6 What drives the models?

Permutation importance on the test period for a LightGBM model fitted once on the development period: how much does the test score drop when one feature is shuffled? This explains the models; it is not used to select anything.
"""),
("code", r"""
try:
    import lightgbm as lgb
    imp_vol = permutation_importance_panel(
        lgb.LGBMRegressor(n_estimators=300, learning_rate=0.01, num_leaves=4, min_child_samples=100, random_state=SEED, verbose=-1, n_jobs=4),
        feat, ALL_FEATURES, "target_absret", cfg.test_start, "regression", n_repeats=3 if FAST else 5, seed=SEED)
    imp_dir = permutation_importance_panel(
        lgb.LGBMClassifier(n_estimators=300, learning_rate=0.01, num_leaves=4, min_child_samples=100, random_state=SEED, verbose=-1, n_jobs=4),
        feat, ALL_FEATURES, "target_up", cfg.test_start, "classification", n_repeats=3 if FAST else 5, seed=SEED)
    imp_vol.to_csv(METRIC_DIR / "permutation_importance_volatility.csv", index=False)
    imp_dir.to_csv(METRIC_DIR / "permutation_importance_direction.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, imp, title in [(axes[0], imp_vol, "Volatility model: score drop when shuffled"),
                           (axes[1], imp_dir, "Direction model: score drop when shuffled")]:
        top_ = imp.head(10).iloc[::-1]
        ax.barh(top_["feature"], top_["importance_pct"], xerr=top_["importance_std_pct"],
                color=[HIGHLIGHT if v > 0 else MUTED for v in top_["importance_pct"]], error_kw={"ecolor": NEUTRAL, "lw": 1})
        ax.axvline(0, color="#191919", lw=0.8); ax.set_title(title)
    axes[0].set_xlabel("Increase in test MSE of |return| when shuffled (%)")
    axes[1].set_xlabel("Increase in test log loss when shuffled (%)")
    fig.tight_layout(); save(fig, "18_feature_importance", FIG_DIR); plt.show()
    display(pd.concat([imp_vol.head(8).reset_index(drop=True).add_prefix("vol_"),
                       imp_dir.head(8).reset_index(drop=True).add_prefix("dir_")], axis=1))
except ImportError:
    print("lightgbm not installed: skipping permutation importance")
"""),
("md", r"""
**How to read it.** Values are the percentage increase in test error (MSE for volatility, log loss for direction) when one feature is shuffled; bigger means the model relied on that feature in a way that still helped out of sample. 

**What we found.** The volatility model leans on one feature: shuffling ATR(14)/price raises test MSE by 5.7%; Bollinger band width, recent returns and market volatility add well under 1% each. That is the volatility-clustering mechanism of §10.5 (recent range predicts upcoming range). For the direction model every feature is below 0.2%, and several error bars are as large as the effect: no single input carries a stable directional signal, which matches §13.4.
"""),
# ============================================================================ 14 backtest
("md", r"""
## 14. Model evaluation in money terms: research backtest (Q7)

Strategies (long-only, equal 1/N sleeve per ticker, rebalanced daily, **10 bps cost per unit of position change**, close-to-close execution, risk-free rate 0):

| Strategy | Position in each stock on day *t* |
|---|---|
| Buy and hold (benchmark) | always 100% |
| Return model long/flat | 100% if the LightGBM return regressor predicts a positive return, else cash |
| Direction model long/flat | 100% if the LightGBM classifier gives P(up) > 0.5, else cash |
| Volatility targeting | min(1, 20% annual vol target / forecast volatility from the HAR model) |

Thresholds (0, 0.5) and the 20% volatility target are fixed in advance, not tuned on the test period.
"""),
("code", r"""
reg_model_for_bt = "lightgbm" if "lightgbm" in reg_preds else "random_forest"
clf_model_for_bt = "lightgbm" if "lightgbm" in clf_preds else "random_forest"
vt = vol_preds["har_linear"].copy()
vt["weight"] = vol_target_weights(vt["pred"], cfg.target_ann_vol).values
bt_table, bt_daily = compare_strategies({
    f"return_model_long_flat ({reg_model_for_bt})": (reg_preds[reg_model_for_bt], "pred", 0.0),
    f"direction_model_long_flat ({clf_model_for_bt})": (clf_preds[clf_model_for_bt], "pred", 0.5),
    "volatility_targeting (har_linear, 20%)": (vt, "weight", None),
}, cost_bps=cfg.cost_bps)
bt_table.to_csv(METRIC_DIR / "backtest_summary.csv")
bt_daily.to_csv(METRIC_DIR / "backtest_daily_returns.csv")
bt_table
"""),
("code", r"""
eq = (1 + bt_daily).cumprod()
ddc = eq / eq.cummax() - 1
cols_bt = [NEUTRAL, PALETTE[1], PALETTE[6], HIGHLIGHT]
fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
for c, col in zip(eq.columns, cols_bt):
    lw = 2.2 if c.startswith(("buy", "volatility")) else 1.4
    axes[0].plot(eq.index, eq[c], color=col, lw=lw, ls="--" if c.startswith("buy") else "-")
    axes[1].plot(ddc.index, ddc[c], color=col, lw=lw, ls="--" if c.startswith("buy") else "-")
axes[0].set_ylabel("Growth of $1 (after costs)")
axes[0].set_title("Out-of-sample research backtest, Jan 2022 – Feb 2023 (10 bps per trade)")
axes[1].set_ylabel("Drawdown"); pct_axis(axes[1])
axes[1].set_title("Volatility targeting cuts the drawdown; return and direction signals do not add value")
axes[0].set_xlim(eq.index[0], eq.index[-1] + pd.Timedelta(days=110))
label_line_ends(axes[0], [(eq[c].iloc[-1], f"{c.split(' (')[0]}  {eq[c].iloc[-1] - 1:+.0%}") for c in eq.columns], eq.index[-1], min_gap=0.06, fontsize=9)
fig.tight_layout(); save(fig, "19_backtest_equity_drawdown", FIG_DIR); plt.show()
"""),
("code", r"""
# Cost sensitivity: same signals, different cost assumptions
sens = []
for bps in [0, 5, 10, 20]:
    tb, _ = compare_strategies({
        "return_model_long_flat": (reg_preds[reg_model_for_bt], "pred", 0.0),
        "direction_model_long_flat": (clf_preds[clf_model_for_bt], "pred", 0.5),
        "volatility_targeting": (vt, "weight", None)}, cost_bps=bps)
    sens.append(tb[["total_return_pct", "sharpe", "max_drawdown_pct"]].assign(cost_bps=bps))
sens = pd.concat(sens).reset_index().pivot(index="strategy", columns="cost_bps", values="sharpe")
sens.columns = [f"Sharpe @ {c} bps" for c in sens.columns]
sens.to_csv(METRIC_DIR / "backtest_cost_sensitivity.csv")
sens
"""),
("md", r"""
**How much of this could be luck?** One 13-month path is a single draw. A circular block bootstrap (blocks of 10 trading days, 2,000 resamples, the same days for both strategies) gives a 95% interval for each difference between volatility targeting and buy-and-hold.
"""),
("code", r"""
vt_col = [c for c in bt_daily.columns if c.startswith("volatility")][0]
boot = block_bootstrap_difference(bt_daily[vt_col], bt_daily["buy_and_hold_equal_weight"], block=10,
                                  n_boot=300 if FAST else 2000, seed=SEED)
boot.to_csv(METRIC_DIR / "backtest_bootstrap_vol_targeting_vs_buy_hold.csv")
boot.round(3)
"""),
("md", r"""
**What the bootstrap says.** The risk reductions are robust: volatility targeting had lower volatility in every resample (−20.1 points, 95% interval −22.7 to −17.4) and a smaller maximum drawdown in every resample (16.0 points better, interval 7.3 to 25.6). The return advantage is not: the 8.4-point smaller loss has an interval of −41.6 to +23.8 and is positive in only 70% of resamples. So the defensible claim is "lower risk in this period", not "better returns".
"""),
("md", r"""
**What we found (Q7).** Over the test period the equal-weight buy-and-hold portfolio lost 29.2% (maximum drawdown −46.4%). The long/flat rules driven by the LightGBM return and direction models did worse on every measure (−39.2% and −45.6%), because they stayed invested on 81–83% of days and their timing was no better than chance while trading cost 10 bps on about a quarter of positions each day. Volatility targeting was invested 52% of the time on average, roughly halved volatility (18.7% vs 38.8%), and cut the loss to −20.8% and the maximum drawdown to −30.4%.

Its Sharpe ratio (−1.03) is nevertheless *lower* than buy-and-hold's (−0.61). With a negative average return, a lower volatility makes the Sharpe ratio more negative, so in a losing period Sharpe does not rank strategies sensibly. The honest summary is that volatility targeting reduced risk and losses in this one bear market, which is its intended use (**risk control, not return prediction**), and this test does not show whether it improves risk-adjusted returns across a full cycle. The cost table shows the ranking does not change between 0 and 20 bps.

**Limitations of this backtest.** One test period of about 13 months, one sector, five hand-picked stocks that all survived (selection and survivorship bias), close-to-close execution with a flat cost, no taxes, no borrowing, and a bear-market test window that flatters any strategy that holds less stock. A lower drawdown in one bear market is not evidence of higher long-run returns, and nothing here should be read as investment advice.
"""),
("md", r"""
### 14.2 Does volatility targeting hold up outside one bear market? (Q7)

The backtest above covers a single bear market, which flatters any rule that holds less stock. Here the HAR volatility model is re-run walk-forward from January 2021 (trained only on earlier dates), so the same rules can be judged in the 2021 bull market as well. A second, model-free rule is added: the classic version of volatility targeting that sizes positions by the **trailing 20-day volatility** (weight = 20% / trailing annualised volatility, capped at 1). Both rules and the windows are fixed in advance; nothing is tuned on these results.
"""),
("code", r"""
t0 = time.time()
vt_win, vt_win_daily = run_vol_targeting_windows(feat, cfg)
vt_win.to_csv(METRIC_DIR / "vol_targeting_by_window.csv", index=False)
vt_win_daily.to_csv(METRIC_DIR / "vol_targeting_daily_2021_2023.csv")
vt_boot = block_bootstrap_difference(vt_win_daily["vol_target_har_forecast"], vt_win_daily["vol_target_rolling_20d"],
                                     block=10, n_boot=300 if FAST else 2000, seed=SEED)
vt_boot.to_csv(METRIC_DIR / "bootstrap_har_vs_rolling_vol_target.csv")
print(f"done in {time.time() - t0:.0f}s")
display(vt_win.pivot_table(index="strategy", columns="window", values=["total_return_pct", "sharpe", "max_drawdown_pct"], sort=False).round(2))
print("\nHAR-sized minus rolling-20d-sized volatility targeting, 2021 - Feb 2023 (block bootstrap):")
vt_boot.round(3)
"""),
("code", r"""
eqw = (1 + vt_win_daily).cumprod()
ddw = eqw / eqw.cummax() - 1
names = {"buy_and_hold_equal_weight": "Buy-and-hold", "vol_target_har_forecast": "Vol targeting, HAR forecast",
         "vol_target_rolling_20d": "Vol targeting, trailing 20-day vol"}
colw = {"buy_and_hold_equal_weight": NEUTRAL, "vol_target_har_forecast": HIGHLIGHT, "vol_target_rolling_20d": PALETTE[2]}
fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
for c in eqw.columns:
    ls = "--" if c.startswith("buy") else "-"
    axes[0].plot(eqw.index, eqw[c], color=colw[c], lw=1.9, ls=ls)
    axes[1].plot(ddw.index, ddw[c], color=colw[c], lw=1.6, ls=ls)
for ax in axes:
    ax.axvspan(pd.Timestamp("2022-01-01"), eqw.index[-1], color=MUTED, alpha=0.12, lw=0)
for x0, txt in [("2021-01-15", "2021: bull market"), ("2022-01-15", "2022 – Feb 2023: bear market")]:
    axes[0].text(pd.Timestamp(x0), 0.04, txt, fontsize=9, va="bottom", color=NEUTRAL, transform=axes[0].get_xaxis_transform())
axes[0].set_ylabel("Growth of $1 (after 10 bps costs)")
axes[0].set_title("Volatility targeting across a bull and a bear market: the simple rule did better than the model")
axes[0].set_xlim(eqw.index[0], eqw.index[-1] + pd.Timedelta(days=150))
label_line_ends(axes[0], [(eqw[c].iloc[-1], f"{names[c]}  {eqw[c].iloc[-1] - 1:+.0%}") for c in eqw.columns],
                eqw.index[-1], min_gap=0.05, fontsize=9)
axes[1].set_ylabel("Drawdown"); pct_axis(axes[1]); axes[1].set_title("Both rules roughly halve the drawdown")
fig.tight_layout(); save(fig, "20_vol_targeting_two_regimes", FIG_DIR); plt.show()
"""),
("md", r"""
**What we found (Q7, robustness).**

* **Volatility targeting itself held up in both regimes.** In the 2021 bull market it gave up return (+29% to +33% vs +43% for buy-and-hold) but cut volatility by about a third and the maximum drawdown from −14.7% to about −8.5%, with a higher Sharpe ratio (1.75–1.88 vs 1.66). Over the whole period January 2021 – February 2023, buy-and-hold ended flat (+1.0%, maximum drawdown −46.4%), the trailing-volatility rule ended +11.7% with a −26.5% drawdown and a Sharpe of 0.39 against 0.18.
* **But the better forecast did not make the better rule.** Although the HAR model forecasts volatility significantly better than a constant (§13.5), sizing positions with it did *worse* than the plain trailing 20-day volatility in both windows: −9.8 percentage points of return over the whole period (bootstrap 95% interval −20.1 to −2.7) and a lower Sharpe ratio (interval −0.44 to −0.08). The HAR weights change about three times as much from day to day (turnover 0.067 vs 0.021), and the gap remains even with zero trading costs, so the extra day-to-day responsiveness of the forecast added noise to the positions rather than value.

**Lesson.** A statistically better forecast is not automatically a better decision. For position sizing, a smooth, simple risk estimate was at least as useful as the model; the model's value is in measuring and monitoring risk, not in trading on it.
"""),
# ============================================================================ sentiment
("md", r"""
### 14.1 The original sentiment analysis

The original project scored current NewsAPI headlines with TextBlob, plotted the label counts and score distributions, and correlated the average score with five end-of-sample prices (n = 5; see §13.0.3). The next cell replays every step of `SA_.ipynb` (bar and pie chart, average score, sorted headlines, summary statistics, histogram, box plot) when a NewsAPI key is available as an environment variable or a Kaggle secret. As an analysis it cannot support conclusions about the stock: the headlines are not dated to the price history, NewsAPI's free tier only returns about the last month of news, and five prices are too few for a correlation. The original notebook also contained a hard-coded API key (now removed; the key must be revoked and a new one used).

The toolkit keeps a sentiment module (`src/tfms/sentiment.py`) with TextBlob or VADER scoring and, more importantly, a **point-in-time alignment** function: a headline published after the 16:00 New York close of day *d* can only inform the forecast for the trading day after *d + 1*. The cell after the replay demonstrates that rule on three illustrative timestamps. No sentiment results are reported because the repository has no dated historical news dataset; adding one (for example a licensed or Kaggle financial-news dataset) is listed under future improvements.
"""),
("code", r"""
# SA_.ipynb, every step in the original order: fetch MSFT headlines from NewsAPI, score them with TextBlob
# polarity, label them with the original rule (> 0 positive, = 0 neutral, < 0 negative), then the original
# charts and tables. Needs a NewsAPI key: the NEWSAPI_KEY environment variable, or on Kaggle a secret named
# NEWSAPI_KEY (Add-ons > Secrets) with internet switched on. No key is ever stored in the repository.
sa = None
NEWS_KEY = get_newsapi_key()
if NEWS_KEY:
    try:
        news_list = fetch_headlines("MSFT", api_key=NEWS_KEY)
        sa = score_headlines(news_list, scorer=textblob_score, labeller=original_label)[["title", "sentiment", "score"]]
        print(f"{len(sa)} MSFT headlines fetched and scored")
    except ImportError as exc:
        print(f"optional package missing ({exc.name}): pip install textblob")
    except Exception as exc:
        print(f"NewsAPI request failed ({exc.__class__.__name__}: {exc}); is internet enabled?")
else:
    print("No NEWSAPI_KEY (environment variable or Kaggle secret): the live sentiment replay is skipped. "
          "No API key is needed for the rest of the notebook.")

if sa is not None and len(sa):
    sa_colors = {"positive": PALETTE[2], "neutral": MUTED, "negative": PALETTE[7]}
    summ = sentiment_summary(sa)
    counts = summ["counts"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(counts.index, counts.values, color=[sa_colors[k] for k in counts.index])
    axes[0].set_title("Sentiment distribution (bar)"); axes[0].set_xlabel("Sentiment"); axes[0].set_ylabel("Headlines")
    axes[1].pie(counts, labels=counts.index, autopct="%1.1f%%", colors=[sa_colors[k] for k in counts.index], startangle=90)
    axes[1].set_title("Sentiment distribution (pie)"); axes[1].axis("equal")
    fig.tight_layout(); save(fig, "14a_sa_distribution", FIG_DIR); plt.show()
    print(f"Average sentiment score: {summ['average_score']:.3f}")
    print("\nHeadlines sorted by sentiment score:")
    display(summ["sorted"])
    print("Summary statistics:")
    display(summ["summary_stats"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(sa["score"], bins=20, color=HIGHLIGHT, edgecolor="white")
    axes[0].set_title("Distribution of sentiment scores"); axes[0].set_xlabel("TextBlob polarity"); axes[0].set_ylabel("Headlines")
    order_ = [k for k in ["positive", "neutral", "negative"] if k in set(sa["sentiment"])]
    sns.boxplot(data=sa, x="sentiment", y="score", order=order_, hue="sentiment", palette=sa_colors, legend=False, ax=axes[1])
    sns.stripplot(data=sa, x="sentiment", y="score", order=order_, color="0.25", alpha=0.5, size=4, jitter=0.2, ax=axes[1])
    axes[1].set_title("Polarity by sentiment label"); axes[1].set_xlabel("Sentiment"); axes[1].set_ylabel("Polarity")
    fig.tight_layout(); save(fig, "14a_sa_scores", FIG_DIR); plt.show()
    print("Note: these are today's headlines from NewsAPI's free tier (about the last month), so they cannot be "
          "matched to the 2020-2023 price history; the scores describe current news only.")
"""),
("code", r"""
demo = pd.DataFrame({
    "published_at": ["2022-03-01T15:30:00-05:00", "2022-03-01T17:05:00-05:00", "2022-03-05T10:00:00-05:00"],
    "ticker": ["AAPL"] * 3, "score": [0.4, -0.6, 0.1],
    "note": ["before close on Tue", "after close on Tue", "Saturday"]})
aligned = align_news_to_trading_days(demo, prices.index)
aligned[["published_at", "note", "usable_for"]]
"""),
("md", r"""
The headline published before Tuesday's close may be used to forecast Wednesday's return; the one published after the close only Thursday's; the Saturday headline only Tuesday of the next week (known at Monday's close). Illustrative timestamps only.
"""),
("md", r"""
### 14.3 Interactive dashboard

The main results are also written to a one-page interactive HTML dashboard (`dashboard.html` in the output folder; plotly is pre-installed on Kaggle). It reads the metric files saved above, so it shows exactly the notebook's numbers: growth of $1 per stock, the original models against naive, every forecasting model against its benchmark, and volatility targeting across both market regimes.
"""),
("code", r"""
dash_path = build_dashboard(METRIC_DIR, DATA_DIR, OUT_DIR / "dashboard.html")
if dash_path is not None:
    print(f"Dashboard written to {show_path(dash_path)} ({dash_path.stat().st_size / 1024:.0f} KB)")
"""),
# ============================================================================ 15-19
("md", r"""
## 15. Key findings

1. **The original result was leakage.** R² ≈ 0.9997 came from using the same day's `Close` to predict `Adj Close`. With only past information, the Random Forest scored below the naive "yesterday's close" rule on every ticker (R² 0.65–0.93 vs 0.87–0.98).
2. **The original models, fixed, do not beat the random walk.** The original Random Forest (2.72% MAPE), the same forest predicting returns (2.21%) and the original LSTM (2.13%) all lose to "tomorrow = today" (2.09%) on average. The Random Forest's loss is significant on most tickers; the LSTM is statistically indistinguishable from copying yesterday's price. Their price correlations of 0.96–0.97 equal the naive forecast's.
3. **Next-day returns were not predictable from price, volume and technical indicators.** Six models, including tuned XGBoost and LightGBM, all had higher error than the zero-return forecast (MAE 2.21–2.28% vs 2.19%) on 1,395 walk-forward predictions; Linear Regression and Ridge were significantly worse.
4. **Next-day direction was not predictable either.** No ML classifier beat 50% accuracy (46–47%, ROC AUC < 0.5); the models carried the bull-market base rate (55.5% up days) into a bear-market test period (48.2% up days).
5. **Volatility was predictable.** A six-feature HAR-style regression explained 8.1% of next-day absolute-return variance out of sample and significantly beat the constant forecast (Diebold–Mariano p = 0.001).
6. **Risk management is where the signal is useful.** In the 2022–2023 test period, volatility targeting cut the loss from −29.2% to −20.8% and the maximum drawdown from −46.4% to −30.4%; long/flat rules based on return and direction models lost more than buy-and-hold after costs. Re-run from January 2021, volatility targeting also halved the drawdown in the 2021 bull market, but the simple rule sized by trailing 20-day volatility beat the rule sized by the HAR forecast (+11.7% vs +1.9% over 2021 – Feb 2023): a better forecast is not automatically a better decision.
7. **Big tech moves together.** Average pairwise correlation is 0.63 and rises in sell-offs, limiting diversification within the sector.
"""),
("md", r"""
## 16. Recommendations

For an investment or risk team using models like these:

* **Benchmark every forecast against the random walk** and report Diebold–Mariano or similar tests. Reject any price-level R² as evidence of skill.
* **Use daily price-based ML for risk, not for direction.** Volatility forecasts are suitable inputs for position sizing, stop distances, VaR limits and option-hedging budgets.
* **Size positions by volatility** (volatility targeting) when the goal is a steadier drawdown profile, starting from the simple trailing-volatility rule; any model-driven sizing must beat that rule, not just buy-and-hold, and should be validated over more market cycles before use with real money.
* **Treat regime shifts as the default.** Retrain on a schedule (walk-forward) and monitor base rates; a classifier's 'up' share drifting far from the realised share is an early warning.
* **Diversify beyond one sector**: correlations among these five stocks rise exactly in sell-offs.

Assumptions: historical relationships persist only partly; costs of 10 bps per trade; results come from one 13-month test window and five stocks.
"""),
("md", r"""
## 17. Limitations

* **Small universe and short history:** five surviving mega-cap tech stocks, about three years of daily data; results do not generalise to all stocks.
* **One out-of-sample period** (Jan 2022 – Feb 2023), a bear market. A different window could change the backtest ranking.
* **Daily close-to-close data only:** no intraday prices, order book, fundamentals or macro data.
* **Absolute return as volatility proxy:** noisy; realised volatility from intraday data would give a cleaner target and higher R².
* **No dated news data,** so the sentiment hypothesis remains untested.
* **Simplified backtest:** flat costs, no slippage model, no taxes, daily rebalancing, risk-free rate set to 0.
* **Multiple comparisons:** many models were compared; an isolated small p-value would need correction before being trusted.
"""),
("md", r"""
## 18. Future improvements

* Extend the data to 2010–present and to a broader universe (for example S&P 500 constituents with delisted names) to test robustness across cycles.
* Add a dated financial-news dataset and test FinBERT or VADER sentiment with the point-in-time alignment already implemented.
* Compare the HAR model with GARCH(1,1) and with realised-volatility targets from intraday data.
* Use purged and embargoed cross-validation (López de Prado) for longer forecast horizons, where label windows overlap.
* Evaluate the volatility-targeting rule over several out-of-sample windows and report the distribution of Sharpe ratios.
"""),
("md", r"""
## 19. References

* Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3).
* Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2).
* Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2).
* Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4).
* Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. *Quantitative Finance*, 1(2).
* Wilder, J. W. (1978). *New Concepts in Technical Trading Systems* (RSI, ATR).
* Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (time-series cross-validation).
* Data: Yahoo Finance daily OHLCV exports, Jan 2020 – Feb 2023.
"""),
("code", r"""
run_info = {
    "fast_mode": FAST, "config": cfg.as_dict(), "rows_feature_table": int(len(feat)),
    "test_predictions_per_model": int(len(next(iter(reg_preds.values())))),
    "runtime_seconds": round(time.time() - T0, 1),
    "python": sys.version.split()[0], "pandas": pd.__version__,
}
(METRIC_DIR / "run_info.json").write_text(json.dumps(run_info, indent=2))
print(json.dumps(run_info, indent=2))
print("Figures:", sorted(p.name for p in FIG_DIR.glob("*.png")))
"""),
]
