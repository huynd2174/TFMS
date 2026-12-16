# Running the notebook on Kaggle

Status: the notebook has **not yet been run on Kaggle**. It was executed end to end locally (full mode and `TFMS_FAST=1` mode), including a run outside the repository with only the CSV files available, which is the Kaggle situation.

1. **Create the dataset.** Kaggle → *Datasets* → *New dataset*. Upload the five files from `data/raw/` (AAPL.csv, AMZN.csv, GOOG.csv, MSFT.csv, TSLA.csv). Keep it private unless you have checked Yahoo Finance's redistribution terms.
2. **Create the notebook.** Kaggle → *Code* → *New notebook* → *File* → *Import notebook* → upload `notebooks/00_complete_analysis.ipynb` (or paste the GitHub URL of the file).
3. **Attach the data.** *Add input* → your dataset. The loader searches every folder under `/kaggle/input/` for `AAPL.csv`, so the dataset name does not matter.
4. **Settings.** Accelerator: none (CPU is enough). Internet: not needed.
5. **Run All.** Expected runtime about 5–8 minutes on a Kaggle CPU (5 minutes on a 4-core machine locally; the original LSTM trained on 5 tickers takes most of it). Outputs are written to `/kaggle/working/outputs/figures` and `/kaggle/working/outputs/metrics`.
6. For a quick check, set `FAST = True` in section 5 (LSTM trained for 10 epochs, smaller grids).

If TensorFlow, XGBoost or LightGBM are missing in a custom environment, those models are skipped with a printed message and the rest runs.
