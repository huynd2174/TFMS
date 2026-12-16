# Data

`raw/` holds daily OHLCV exports from Yahoo Finance for AAPL, AMZN, GOOG, MSFT and TSLA, 2020-01-02 to 2023-02-10 (TSLA from 2020-01-13). They are the files of the original project, unchanged, so results are reproducible offline.

| File | Rows | First date | Last date |
|---|---|---|---|
| AAPL.csv | 784 | 2020-01-02 | 2023-02-10 |
| AMZN.csv | 784 | 2020-01-02 | 2023-02-10 |
| GOOG.csv | 784 | 2020-01-02 | 2023-02-10 |
| MSFT.csv | 784 | 2020-01-02 | 2023-02-10 |
| TSLA.csv | 777 | 2020-01-13 | 2023-02-10 |

Columns are described in `docs/data_dictionary.md`. Quality checks (all zero: missing values, duplicate dates, non-positive prices, OHLC inconsistencies, zero-volume days) are in `reports/metrics/data_quality.csv`.

Yahoo Finance data is provided for personal and research use; check Yahoo's terms before redistributing it. No personal or sensitive data is included.

On Kaggle, upload the five CSV files as a private dataset and attach it to the notebook; the loader finds them anywhere under `/kaggle/input/`.
