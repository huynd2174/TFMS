# Executive summary

**Scope.** Daily prices of AAPL, AMZN, GOOG, MSFT and TSLA, January 2020 – February 2023 (3,913 ticker-days). Models are tested out of sample on January 2022 – February 2023 (1,395 predictions per model, walk-forward, refit monthly). All numbers below come from `reports/metrics/` produced by `notebooks/00_complete_analysis.ipynb`.

| Finding | Evidence |
|---|---|
| The original Random Forest and LSTM, re-run with only their bugs fixed, do not beat "tomorrow = today" | Price MAPE: RF 2.72%, RF on returns 2.21%, LSTM 2.13% vs naive 2.09% (test 29 Jun 2022 – 10 Feb 2023). RF significantly worse on 4 of 5 tickers; LSTM statistically indistinguishable from naive (3 seeds, Diebold–Mariano) |
| The original R² ≈ 0.9997 was data leakage | Same-day `Close` used to predict `Adj Close`. With only past data the Random Forest scored below "yesterday's close" for all five tickers (R² 0.65–0.93 vs 0.87–0.98) |
| Next-day returns were not predictable | All six models had higher MAE than the zero-return forecast (2.21–2.28% vs 2.19%); Linear Regression and Ridge significantly worse (Diebold–Mariano p = 0.008, 0.044) |
| Next-day direction was not predictable | ML classifiers 46–47% accuracy, ROC AUC 0.465–0.470; they predicted "up" on 79–88% of days learned from a 55.5%-up development period, while the test period had 48.2% up days |
| Volatility was predictable | HAR-style regression: out-of-sample R² 0.081 for next-day absolute return vs −0.036 for a constant forecast; RMSE 1.94% vs 2.06%; Diebold–Mariano p = 0.001 |
| Volatility targeting reduced losses in the 2022 bear market | Total return −20.8% vs −29.2% for equal-weight buy-and-hold, max drawdown −30.4% vs −46.4%, volatility 18.7% vs 38.8% (10 bps costs). Sharpe −1.03 vs −0.61: in a losing period lower volatility makes Sharpe more negative, so this test does not show better risk-adjusted returns |
| A better volatility forecast did not make a better rule | Jan 2021 – Feb 2023 (bull + bear year): targeting by trailing 20-day volatility +11.7%, Sharpe 0.39, max drawdown −26.5%; by the HAR forecast +1.9%, 0.14, −30.4%; buy-and-hold +1.0%, 0.18, −46.4%. The gap between the two rules is significant in a block bootstrap |
| Model-timed long/flat rules lost more than buy-and-hold | −39.2% (return model) and −45.6% (direction model) after costs |
| Diversification within big tech is limited | Mean pairwise return correlation 0.63, rising with volatility (Spearman 0.53) |

**Recommendation.** Use price-based ML for risk sizing (volatility forecasts), not for calling direction; always benchmark against the random walk; validate any strategy over several market cycles before use, and against the simple trailing-volatility rule, which beat the model-driven rule here. These are research results on one 13-month window and five surviving stocks, not investment advice.
