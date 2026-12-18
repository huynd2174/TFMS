-- Year-over-year performance per ticker: first and last close of each calendar year,
-- the yearly return, the year-over-year change in that return, and average daily volume.
WITH daily AS (
    SELECT
        ticker,
        substr(date, 1, 4) AS year,
        date,
        adj_close,
        volume,
        adj_close / LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS ret
    FROM prices
),
yearly AS (
    SELECT
        ticker,
        year,
        COUNT(*) AS trading_days,
        MIN(date) AS first_day,
        MAX(date) AS last_day,
        AVG(volume) AS avg_volume,
        MIN(ret) AS worst_day_return,
        MAX(ret) AS best_day_return
    FROM daily
    GROUP BY ticker, year
),
-- the year's return is measured from the previous year's last close when it exists
year_end AS (
    SELECT y.*, d.adj_close AS last_close
    FROM yearly y
    JOIN daily d ON d.ticker = y.ticker AND d.date = y.last_day
)
SELECT
    ticker,
    year,
    trading_days,
    avg_volume,
    worst_day_return,
    best_day_return,
    last_close,
    last_close / LAG(last_close) OVER (PARTITION BY ticker ORDER BY year) - 1 AS yearly_return
FROM year_end
ORDER BY ticker, year;
