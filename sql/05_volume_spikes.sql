-- Top 10 volume spikes per ticker: days with volume above 2x the trailing 20-day average
-- (the average excludes the day itself), and the return on that day.
WITH v AS (
    SELECT
        ticker,
        date,
        volume,
        adj_close / LAG(adj_close) OVER w - 1 AS ret,
        AVG(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_vol_20,
        COUNT(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS n_prev
    FROM prices
    WINDOW w AS (PARTITION BY ticker ORDER BY date)
),
spikes AS (
    SELECT
        ticker, date, volume, ret,
        volume / avg_vol_20 AS volume_ratio,
        ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY volume / avg_vol_20 DESC) AS spike_rank
    FROM v
    WHERE n_prev = 20 AND volume > 2 * avg_vol_20
)
SELECT ticker, spike_rank, date, volume, volume_ratio, ret
FROM spikes
WHERE spike_rank <= 10
ORDER BY ticker, spike_rank;
