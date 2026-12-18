# Running the notebook on Kaggle

Status: **tested on Kaggle** on 16 December 2026, as a private notebook (Save Version → Save & Run All, CPU, internet off, Python 3.13.18, pandas 2.3.3). Run All finished in 566 s (Version 2) and, after the self-review additions (3 LSTM seeds, GARCH, bootstrap), in 745 s (Version 3) and, with the two-regime backtest and dashboard, in 829 s (Version 5) and, with the step-by-step replay of the original notebooks (§13.0), in 910 s (Version 6, 18 December 2026), with only the CSV dataset attached; the two-regime results match the local run exactly. All metrics match the local run except the LSTM (mean MAPE 2.12–2.18% across seeds on Kaggle vs 2.13% locally), because TensorFlow training is not bit-for-bit reproducible across machines; the conclusions do not change.

1. **Create the dataset.** Kaggle → *Datasets* → *New dataset*. Upload the five files from `data/raw/` (AAPL.csv, AMZN.csv, GOOG.csv, MSFT.csv, TSLA.csv). Keep it private unless you have checked Yahoo Finance's redistribution terms.
2. **Create the notebook.** Kaggle → *Code* → *New notebook* → *File* → *Import notebook* → upload `notebooks/00_complete_analysis.ipynb` (or paste the GitHub URL of the file).
3. **Attach the data.** *Add input* → your dataset. The loader searches every folder under `/kaggle/input/` for `AAPL.csv`, so the dataset name does not matter.
4. **Settings.** Accelerator: none (CPU is enough). Internet: not needed.
5. **Run All.** Expected runtime about 14 minutes on a Kaggle CPU (910 s in the latest tested run, about 6 minutes on a 4-core machine locally; the original LSTM trained on 5 tickers × 3 seeds takes most of it). Outputs are written to `/kaggle/working/outputs/figures` and `/kaggle/working/outputs/metrics`.
6. For a quick check, set `FAST = True` in section 5 (LSTM trained for 10 epochs, smaller grids).

If TensorFlow, XGBoost or LightGBM are missing in a custom environment, those models are skipped with a printed message and the rest runs.
