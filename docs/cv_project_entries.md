# CV entries for this project

All numbers come from `reports/metrics/` (walk-forward test, Jan 2022 – Feb 2023). They are **analysis and simulation results**, not business impact: no model was deployed and no money was traded.

- Title: Financial Market Analytics and Machine Learning for Stock Trend Forecasting
- Original development: university project, first uploaded to GitHub on 15 November 2024
- Enhancement: December 2026 (branch `upgrade/financial-analytics`)
- GitHub: github.com/huynd2174/TFMS
- Kaggle: not published yet (do not add a link until it is)

## Data Analyst version

- Audited my original stock-forecasting project, traced its reported R² of 0.9997 to same-day data leakage, and re-ran the original Random Forest, LSTM and correlation analysis with the leaks fixed: none beat a naive "yesterday's close" forecast.
- Analysed 3,913 ticker-days of 5 tech stocks (2020–2023) with Python and SQL (SQLite window functions, CTEs, gaps-and-islands), covering risk-return, drawdowns (up to −74%), correlation (mean 0.63) and volume patterns.
- Built 16 publication-quality charts, an interactive Plotly dashboard and an executive summary showing that big-tech diversification weakens in sell-offs and that volatility, not direction, is forecastable.
- Simulated a volatility-targeting rule that reduced the 2022 bear-market loss from −29.2% to −20.8% and maximum drawdown from −46.4% to −30.4% versus buy-and-hold, after 10 bps costs; a block bootstrap showed the drawdown reduction is robust but the return gain is not, and a second regime (2021 bull market) showed a simple trailing-volatility rule beat the model-driven one.

## Data Scientist version

- Fixed the original Random Forest and LSTM (same-day inputs, scaler fitted on test data) and showed that, once fixed, both lose to a naive forecast (mean MAPE 2.72% and 2.13% vs 2.09%); Diebold–Mariano tests over 3 LSTM seeds showed the RF is significantly worse and the LSTM indistinguishable from naive.
- Extended the project into a leakage-free walk-forward benchmark of 13 models (Ridge, Random Forest, XGBoost, LightGBM, Logistic Regression and baselines) on 1,395 out-of-sample predictions, with hyperparameters tuned by time-series CV on earlier data only.
- Showed with Diebold–Mariano and binomial tests that no model beat the random walk for next-day returns (MAE 2.21–2.28% vs 2.19%) or direction (accuracy 46–47%), and diagnosed the cause as a bull-to-bear base-rate shift (55.5% vs 48.2% up days).
- Forecast next-day volatility with a 6-feature HAR-style regression, reaching out-of-sample R² 0.081 vs −0.036 for a constant forecast and 0.037 for a GARCH(1,1) benchmark (both DM p = 0.001), and explained it with permutation importance.
- Engineered 30 technical and market features (RSI, MACD, Bollinger, ATR) with a unit test proving no feature uses future prices; 43 pytest tests in total.

## Data Engineer version

- Restructured a notebook-only project into a tested Python package (14 modules, original models kept and fixed), SQL layer (6 SQLite queries verified against pandas) and a single Kaggle-ready notebook generated from the package, with a consistency check in CI.
- Made the pipeline reproducible offline: automatic data discovery for Kaggle/local paths, fixed seeds, fast smoke-test mode, GitHub Actions running 43 tests and the notebook; identical results on two library stacks.
- Removed a hard-coded API key and absolute local paths, and added point-in-time alignment logic so news data can only be used after it was published.

## LaTeX (matches the `\entry` / `\tech` macros of the current CV)

Data Scientist version (recommended for DS / Applied AI roles):

```latex
\entry{Financial Market Analytics and ML for Stock Trend Forecasting}{Nov 2024; rebuilt Dec 2026}
\tech{Python, scikit-learn, XGBoost, LightGBM, statsmodels, SQLite, pytest}{github.com/huynd2174/TFMS}
\begin{itemize}
    \item Fixed the original Random Forest and LSTM (same-day inputs, scaler fitted on test data; reported $R^2 = 0.9997$); once fixed, both lost to a naive forecast (MAPE 2.72\% and 2.13\% vs 2.09\%), checked with Diebold--Mariano tests and 3 LSTM seeds.
    \item Extended it to a walk-forward benchmark of 13 models (incl. XGBoost, LightGBM) on 1{,}395 out-of-sample predictions, tuning only on earlier data.
    \item Showed with Diebold--Mariano and binomial tests that no model beat the random walk for next-day returns (MAE 2.21--2.28\% vs 2.19\%) or direction (46--47\% accuracy), and traced the failure to a bull-to-bear base-rate shift.
    \item Forecast next-day volatility with a HAR-style model (out-of-sample $R^2$ 0.081 vs $-0.036$, DM $p = 0.001$); a volatility-targeting simulation cut the 2022 drawdown from $-46.4\%$ to $-30.4\%$ after costs.
\end{itemize}
```

Data Analyst version:

```latex
\entry{Financial Market Analytics and ML for Stock Trend Forecasting}{Nov 2024; rebuilt Dec 2026}
\tech{Python, pandas, SQL (SQLite), Matplotlib, Seaborn, scikit-learn}{github.com/huynd2174/TFMS}
\begin{itemize}
    \item Analysed 3{,}913 ticker-days of 5 tech stocks (2020--2023) with Python and SQL window functions, covering returns, drawdowns (up to $-74\%$), correlation and volume.
    \item Traced a reported $R^2$ of 0.9997 to same-day data leakage; with past data only, the model lost to a naive ``yesterday's close'' rule on all 5 tickers.
    \item Simulated volatility targeting that reduced the 2022 loss from $-29.2\%$ to $-20.8\%$ and max drawdown from $-46.4\%$ to $-30.4\%$ vs buy-and-hold, after 10 bps costs.
\end{itemize}
```

Data Engineer version:

```latex
\entry{Financial Market Analytics and ML for Stock Trend Forecasting}{Nov 2024; rebuilt Dec 2026}
\tech{Python, SQLite, pytest, GitHub Actions, Jupyter}{github.com/huynd2174/TFMS}
\begin{itemize}
    \item Refactored notebook-only code into a tested Python package, 6 SQL queries verified against pandas, and a Kaggle-ready notebook generated from the package with a CI consistency check.
    \item Made the pipeline reproducible offline (path discovery, fixed seeds, smoke-test mode, 43 tests in CI) and removed a hard-coded API key and absolute local paths.
    \item Implemented leakage controls (lagged features, date-based walk-forward, point-in-time news alignment) proven by unit tests.
\end{itemize}
```
