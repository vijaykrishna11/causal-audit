-- DuckDB SQL Experimentation Readout: Hillstrom MineThatData 3-arm Email RCT
-- Executed against view `hillstrom` pointing to processed Parquet.

-- [name: arm_summary]
SELECT
    segment,
    COUNT(*) AS n_customers,
    ROUND(COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (), 6) AS arm_share,
    ROUND(AVG(visit), 6) AS visit_rate,
    ROUND(AVG(conversion), 6) AS conversion_rate,
    ROUND(AVG(spend), 4) AS avg_spend_all,
    ROUND(SUM(CASE WHEN spend > 0 THEN 1 ELSE 0 END) * 1.0 / COUNT(*), 6) AS pct_positive_spend,
    ROUND(MAX(spend), 2) AS max_spend,
    ROUND(AVG(CASE WHEN spend > 0 THEN spend END), 2) AS avg_spend_among_buyers,
    ROUND(AVG(history), 2) AS avg_prior_history,
    ROUND(AVG(recency), 3) AS avg_recency
FROM hillstrom
GROUP BY segment
ORDER BY segment;

-- [name: channel_subgroup_lift]
WITH by_seg AS (
    SELECT
        channel,
        segment,
        COUNT(*) AS n_customers,
        AVG(visit) AS visit_rate,
        AVG(conversion) AS conversion_rate,
        AVG(spend) AS avg_spend
    FROM hillstrom
    GROUP BY channel, segment
),
ctrl AS (
    SELECT channel, visit_rate AS ctrl_visit, conversion_rate AS ctrl_conv, avg_spend AS ctrl_spend
    FROM by_seg
    WHERE segment = 'No E-Mail'
)
SELECT
    b.channel,
    b.segment,
    b.n_customers,
    ROUND(b.visit_rate, 6) AS visit_rate,
    ROUND(b.visit_rate - c.ctrl_visit, 6) AS visit_lift_vs_ctrl,
    ROUND(b.conversion_rate, 6) AS conversion_rate,
    ROUND(b.conversion_rate - c.ctrl_conv, 6) AS conv_lift_vs_ctrl,
    ROUND(b.avg_spend, 4) AS avg_spend,
    ROUND(b.avg_spend - c.ctrl_spend, 4) AS spend_lift_vs_ctrl
FROM by_seg b
JOIN ctrl c USING (channel)
WHERE b.segment <> 'No E-Mail'
ORDER BY b.channel, b.segment;

-- [name: history_segment_lift]
WITH by_hist AS (
    SELECT
        history_segment,
        segment,
        COUNT(*) AS n_customers,
        AVG(visit) AS visit_rate,
        AVG(spend) AS avg_spend
    FROM hillstrom
    GROUP BY history_segment, segment
),
ctrl AS (
    SELECT history_segment, visit_rate AS ctrl_visit, avg_spend AS ctrl_spend
    FROM by_hist
    WHERE segment = 'No E-Mail'
)
SELECT
    b.history_segment,
    b.segment,
    b.n_customers,
    ROUND(b.visit_rate, 6) AS visit_rate,
    ROUND(b.visit_rate - c.ctrl_visit, 6) AS visit_lift_vs_ctrl,
    ROUND(b.avg_spend, 4) AS avg_spend,
    ROUND(b.avg_spend - c.ctrl_spend, 4) AS spend_lift_vs_ctrl
FROM by_hist b
JOIN ctrl c USING (history_segment)
WHERE b.segment <> 'No E-Mail'
ORDER BY b.history_segment, b.segment;
