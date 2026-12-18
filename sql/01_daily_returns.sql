-- Daily simple return per ticker using the LAG window function.
-- Adjusted close is used so dividends do not show up as price drops.
SELECT
    ticker,
    date,
    adj_close,
    adj_close / LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS daily_return
FROM prices
ORDER BY ticker, date;
