# Repository audit: before and after (TFMS)

Self-assessment by the upgrade, using the rubric requested for the portfolio review. Scores are judgement, not measurements; the evidence column says what each is based on.

## Before (main branch, commit 898dd2b)

| Item | Finding |
|---|---|
| Structure | 4 notebooks + 5 CSV in the root, no package, no tests, no requirements file |
| Notebooks | Code only, Vietnamese prints, no narrative; `RFR__.ipynb` reads `C:/Users/DELL/Downloads/data/AAPL.csv` |
| Leakage | RF: same-day `Close` → `Adj Close` with random split (R² 0.9997). LSTM: MinMaxScaler fitted on the full series before the split; R² computed on scaled prices. RF also used `train_test_split(shuffle=True)` and `cross_val_score` without time ordering |
| Sentiment | Live NewsAPI headlines (undated relative to prices) scored by TextBlob; **API key hard-coded** in `SA_.ipynb` |
| "Correlation analysis" | Pearson correlation on 5 hand-typed numbers (one per ticker) |
| Evaluation | No baseline, R² on price levels, "tomorrow" forecast = last row copied with date + 1 |
| README | Vietnamese, describes "GridSearchCV optimisation" and claims accuracy without evidence |
| Git history | 5 commits (upload + README edits) |

## After (branch `upgrade/financial-analytics-full`)

| Item | Now |
|---|---|
| Notebook | `notebooks/00_complete_analysis.ipynb`, 19 sections, Run All in about 6–7 minutes on CPU (local), Kaggle path detection, fast mode |
| Original pipeline | All four original notebooks kept in `notebooks/legacy/`; their Random Forest, LSTM, correlation analysis and TextBlob sentiment are re-run with the bugs fixed in `src/tfms/original.py` and notebook §13.1–13.2 |
| Package | `src/tfms/` (14 modules) shared by notebook, scripts and tests |
| Evaluation | Date-based walk-forward, CV tuning on development data only, naive baselines, Diebold–Mariano and binomial tests |
| Analysis | Data quality, risk-return, drawdowns, correlation, volume, distribution tests (JB, ADF, Ljung–Box), regimes, SQL analytics, leakage audit, 3 forecasting tasks, permutation importance, backtest with cost sensitivity |
| Tests | 43 pytest tests (original-model fixes, leakage, chronology, indicators, metrics, strategy accounting, SQL vs pandas, news alignment, notebook consistency); CI workflow |
| Security | Key removed from the working tree; it is still in git history and must be revoked |

## Scores (out of 100)

| Criterion | Max | Before | After | Main reason for the after score |
|---|---|---|---|---|
| Data Analysis | 25 | 4 | 21 | Full financial EDA with statistical tests; universe is small (5 stocks, 3 years) |
| Business Understanding | 15 | 3 | 12 | Risk-management framing; position-sizing rules tested in a bull and a bear year, and the model-driven rule compared with the simple rule a desk would actually use; no client constraints |
| Technical Implementation | 15 | 4 | 14 | Leakage-free pipeline, tuned models, significance tests, GARCH(1,1) benchmark, block bootstrap of the backtest; no intraday data |
| Data Visualization | 15 | 4 | 14 | 16 consistent, annotated figures, every original chart replayed next to its fixed version (§13.0), and an interactive Plotly dashboard built from the saved metrics |
| Reproducibility | 10 | 2 | 9 | Seeds, offline data, 56 tests, original notebooks replayed step by step with their published numbers reproduced, CI, two library stacks, Run All tested on Kaggle (910 s, CPU, Version 6); LSTM varies across machines, documented and tested over 3 seeds |
| Documentation | 10 | 4 | 9 | English README, methodology, data dictionary, Kaggle guide, Vietnamese interview guide |
| Portfolio Value | 10 | 2 | 8 | Strong honest-evaluation story; headline result is "volatility yes, direction no", which needs explaining in interviews |
| **Total** | **100** | **23** | **87** | |
