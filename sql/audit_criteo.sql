-- DuckDB SQL Experimentation Readout: Criteo Uplift v2.1
-- Executed against view `criteo` pointing to processed Parquet.

-- [name: arm_summary]
SELECT
    treatment,
    COUNT(*) AS n_users,
    ROUND(COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (), 6) AS arm_share,
    SUM(exposure) AS n_exposed,
    ROUND(AVG(exposure), 6) AS exposure_rate,
    SUM(visit) AS n_visits,
    ROUND(AVG(visit), 6) AS visit_rate,
    SUM(conversion) AS n_conversions,
    ROUND(AVG(conversion), 6) AS conversion_rate,
    SUM(CASE WHEN visit = 0 AND conversion = 1 THEN 1 ELSE 0 END) AS conv_without_visit
FROM criteo
GROUP BY treatment
ORDER BY treatment;

-- [name: exposure_compliance]
SELECT
    treatment,
    exposure,
    COUNT(*) AS n_users,
    ROUND(COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY treatment), 6) AS share_within_arm,
    ROUND(AVG(visit), 6) AS visit_rate,
    ROUND(AVG(conversion), 6) AS conversion_rate
FROM criteo
GROUP BY treatment, exposure
ORDER BY treatment, exposure;

-- [name: feature_balance]
WITH stats AS (
    SELECT
        UNNEST(['f0','f1','f2','f3','f4','f5','f6','f7','f8','f9','f10','f11']) AS feature,
        UNNEST([
            AVG(CASE WHEN treatment = 0 THEN f0 END), AVG(CASE WHEN treatment = 0 THEN f1 END),
            AVG(CASE WHEN treatment = 0 THEN f2 END), AVG(CASE WHEN treatment = 0 THEN f3 END),
            AVG(CASE WHEN treatment = 0 THEN f4 END), AVG(CASE WHEN treatment = 0 THEN f5 END),
            AVG(CASE WHEN treatment = 0 THEN f6 END), AVG(CASE WHEN treatment = 0 THEN f7 END),
            AVG(CASE WHEN treatment = 0 THEN f8 END), AVG(CASE WHEN treatment = 0 THEN f9 END),
            AVG(CASE WHEN treatment = 0 THEN f10 END), AVG(CASE WHEN treatment = 0 THEN f11 END)
        ]) AS mean_ctrl,
        UNNEST([
            AVG(CASE WHEN treatment = 1 THEN f0 END), AVG(CASE WHEN treatment = 1 THEN f1 END),
            AVG(CASE WHEN treatment = 1 THEN f2 END), AVG(CASE WHEN treatment = 1 THEN f3 END),
            AVG(CASE WHEN treatment = 1 THEN f4 END), AVG(CASE WHEN treatment = 1 THEN f5 END),
            AVG(CASE WHEN treatment = 1 THEN f6 END), AVG(CASE WHEN treatment = 1 THEN f7 END),
            AVG(CASE WHEN treatment = 1 THEN f8 END), AVG(CASE WHEN treatment = 1 THEN f9 END),
            AVG(CASE WHEN treatment = 1 THEN f10 END), AVG(CASE WHEN treatment = 1 THEN f11 END)
        ]) AS mean_treat,
        UNNEST([
            VAR_SAMP(CASE WHEN treatment = 0 THEN f0 END), VAR_SAMP(CASE WHEN treatment = 0 THEN f1 END),
            VAR_SAMP(CASE WHEN treatment = 0 THEN f2 END), VAR_SAMP(CASE WHEN treatment = 0 THEN f3 END),
            VAR_SAMP(CASE WHEN treatment = 0 THEN f4 END), VAR_SAMP(CASE WHEN treatment = 0 THEN f5 END),
            VAR_SAMP(CASE WHEN treatment = 0 THEN f6 END), VAR_SAMP(CASE WHEN treatment = 0 THEN f7 END),
            VAR_SAMP(CASE WHEN treatment = 0 THEN f8 END), VAR_SAMP(CASE WHEN treatment = 0 THEN f9 END),
            VAR_SAMP(CASE WHEN treatment = 0 THEN f10 END), VAR_SAMP(CASE WHEN treatment = 0 THEN f11 END)
        ]) AS var_ctrl,
        UNNEST([
            VAR_SAMP(CASE WHEN treatment = 1 THEN f0 END), VAR_SAMP(CASE WHEN treatment = 1 THEN f1 END),
            VAR_SAMP(CASE WHEN treatment = 1 THEN f2 END), VAR_SAMP(CASE WHEN treatment = 1 THEN f3 END),
            VAR_SAMP(CASE WHEN treatment = 1 THEN f4 END), VAR_SAMP(CASE WHEN treatment = 1 THEN f5 END),
            VAR_SAMP(CASE WHEN treatment = 1 THEN f6 END), VAR_SAMP(CASE WHEN treatment = 1 THEN f7 END),
            VAR_SAMP(CASE WHEN treatment = 1 THEN f8 END), VAR_SAMP(CASE WHEN treatment = 1 THEN f9 END),
            VAR_SAMP(CASE WHEN treatment = 1 THEN f10 END), VAR_SAMP(CASE WHEN treatment = 1 THEN f11 END)
        ]) AS var_treat
    FROM criteo
)
SELECT
    feature,
    ROUND(mean_ctrl, 6) AS mean_ctrl,
    ROUND(mean_treat, 6) AS mean_treat,
    ROUND(mean_treat - mean_ctrl, 6) AS diff,
    ROUND((mean_treat - mean_ctrl) / NULLIF(SQRT(0.5 * (var_ctrl + var_treat)), 0), 6) AS smd
FROM stats
ORDER BY ABS((mean_treat - mean_ctrl) / NULLIF(SQRT(0.5 * (var_ctrl + var_treat)), 0)) DESC;

-- [name: itt_and_iv_sql]
WITH agg AS (
    SELECT
        AVG(CASE WHEN treatment = 1 THEN exposure ELSE NULL END) AS exp_t,
        AVG(CASE WHEN treatment = 0 THEN exposure ELSE NULL END) AS exp_c,
        AVG(CASE WHEN treatment = 1 THEN visit ELSE NULL END) AS visit_t,
        AVG(CASE WHEN treatment = 0 THEN visit ELSE NULL END) AS visit_c,
        AVG(CASE WHEN treatment = 1 THEN conversion ELSE NULL END) AS conv_t,
        AVG(CASE WHEN treatment = 0 THEN conversion ELSE NULL END) AS conv_c
    FROM criteo
)
SELECT
    ROUND(exp_t - exp_c, 6) AS first_stage_compliance,
    ROUND(visit_t - visit_c, 6) AS itt_visit,
    ROUND((visit_t - visit_c) / NULLIF(exp_t - exp_c, 0), 6) AS late_iv_visit,
    ROUND(conv_t - conv_c, 6) AS itt_conversion,
    ROUND((conv_t - conv_c) / NULLIF(exp_t - exp_c, 0), 6) AS late_iv_conversion
FROM agg;

-- [name: f0_quantile_hte]
WITH binned AS (
    SELECT
        NTILE(5) OVER (ORDER BY f0) AS f0_quintile,
        treatment,
        exposure,
        visit,
        conversion,
        f0
    FROM criteo
)
SELECT
    f0_quintile,
    ROUND(MIN(f0), 4) AS f0_min,
    ROUND(MAX(f0), 4) AS f0_max,
    COUNT(*) AS n_rows,
    ROUND(AVG(CASE WHEN treatment = 0 THEN visit END), 6) AS visit_ctrl,
    ROUND(AVG(CASE WHEN treatment = 1 THEN visit END), 6) AS visit_treat,
    ROUND(AVG(CASE WHEN treatment = 1 THEN visit END) - AVG(CASE WHEN treatment = 0 THEN visit END), 6) AS itt_visit_diff,
    ROUND(AVG(CASE WHEN treatment = 1 THEN exposure END), 6) AS exposure_rate_treat
FROM binned
GROUP BY f0_quintile
ORDER BY f0_quintile;
