-- Running total of traded dollar volume per ticker across years, and the longest run of
-- consecutive up days that started in each year (a gaps-and-islands query).
WITH d AS (
    SELECT
        ticker,
        date,
        substr(date, 1, 4) AS year,
        close * volume AS dollar_volume,
        CASE WHEN adj_close > LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) THEN 1 ELSE 0 END AS up_day,
        ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date) AS rn
    FROM prices
),
islands AS (
    -- within a run of consecutive up days, rn and the per-(ticker, up_day) row number grow together,
    -- so their difference is constant and identifies the run
    SELECT
        ticker, date, up_day,
        rn - ROW_NUMBER() OVER (PARTITION BY ticker, up_day ORDER BY date) AS grp
    FROM d
),
streaks AS (
    SELECT ticker, substr(MIN(date), 1, 4) AS year, MIN(date) AS streak_start, MAX(date) AS streak_end,
           COUNT(*) AS streak_days
    FROM islands
    WHERE up_day = 1
    GROUP BY ticker, grp
),
best_streak AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker, year ORDER BY streak_days DESC, streak_start) AS r
    FROM streaks
),
dollar AS (
    SELECT ticker, year, SUM(dollar_volume) AS dollar_volume_year
    FROM d
    GROUP BY ticker, year
)
SELECT
    x.ticker,
    x.year,
    x.dollar_volume_year,
    SUM(x.dollar_volume_year) OVER (PARTITION BY x.ticker ORDER BY x.year) AS running_dollar_volume,
    b.streak_days AS longest_up_streak_days,
    b.streak_start,
    b.streak_end
FROM dollar x
LEFT JOIN best_streak b ON b.ticker = x.ticker AND b.year = x.year AND b.r = 1
ORDER BY x.ticker, x.year;
