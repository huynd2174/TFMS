-- Month-end price, month-over-month return and the rank of each ticker within the month.
WITH ranked_days AS (
    SELECT
        ticker,
        substr(date, 1, 7) AS month,
        date,
        adj_close,
        ROW_NUMBER() OVER (PARTITION BY ticker, substr(date, 1, 7) ORDER BY date DESC) AS rn
    FROM prices
),
month_end AS (
    SELECT ticker, month, adj_close AS month_end_close
    FROM ranked_days
    WHERE rn = 1
),
monthly AS (
    SELECT
        ticker,
        month,
        month_end_close,
        month_end_close / LAG(month_end_close) OVER (PARTITION BY ticker ORDER BY month) - 1 AS mom_return
    FROM month_end
)
SELECT
    ticker,
    month,
    month_end_close,
    mom_return,
    RANK() OVER (PARTITION BY month ORDER BY mom_return DESC) AS rank_in_month
FROM monthly
WHERE mom_return IS NOT NULL
ORDER BY month, rank_in_month;
