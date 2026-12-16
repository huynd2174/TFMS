-- 20- and 50-day moving averages, running all-time high and drawdown from it.
-- Moving averages are NULL until the window is full, to match pandas rolling().mean().
WITH base AS (
    SELECT
        ticker,
        date,
        adj_close,
        ROW_NUMBER() OVER w AS day_number,
        AVG(adj_close) OVER (w ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20_raw,
        AVG(adj_close) OVER (w ROWS BETWEEN 49 PRECEDING AND CURRENT ROW) AS ma50_raw,
        MAX(adj_close) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_max
    FROM prices
    WINDOW w AS (PARTITION BY ticker ORDER BY date)
)
SELECT
    ticker,
    date,
    adj_close,
    CASE WHEN day_number >= 20 THEN ma20_raw END AS ma20,
    CASE WHEN day_number >= 50 THEN ma50_raw END AS ma50,
    running_max,
    adj_close / running_max - 1 AS drawdown
FROM base
ORDER BY ticker, date;
