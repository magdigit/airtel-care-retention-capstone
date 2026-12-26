
-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id
LIMIT 10 OFFSET 5;


-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(
        100.0 * SUM(s.churned) / COUNT(s.subscriber_id),
        2
    ) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;


-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;


-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;


-- name: q05_set_operations
WITH
billing_subscribers AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router_subscribers AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
),
union_all_result AS (
    SELECT subscriber_id FROM billing_subscribers
    UNION ALL
    SELECT subscriber_id FROM router_subscribers
),
union_result AS (
    SELECT subscriber_id FROM billing_subscribers
    UNION
    SELECT subscriber_id FROM router_subscribers
),
intersect_result AS (
    SELECT subscriber_id FROM billing_subscribers
    INTERSECT
    SELECT subscriber_id FROM router_subscribers
),
billing_only_result AS (
    SELECT subscriber_id FROM billing_subscribers
    EXCEPT
    SELECT subscriber_id FROM router_subscribers
)
SELECT
    (SELECT COUNT(*) FROM union_all_result) AS n_union_all,
    (SELECT COUNT(*) FROM union_result) AS n_union,
    (SELECT COUNT(*) FROM intersect_result) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_result) AS n_billing_only;


-- name: q06_slow_billing_subscribers
WITH billing_by_subscriber AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
slow_billing AS (
    SELECT *
    FROM billing_by_subscriber
    WHERE avg_hours > (
        SELECT AVG(resolution_hours)
        FROM tickets
        WHERE category = 'billing'
          AND resolution_hours IS NOT NULL
    )
)
SELECT
    subscriber_id,
    n_tickets,
    ROUND(avg_hours, 2) AS avg_hours
FROM slow_billing
ORDER BY avg_hours DESC, subscriber_id
LIMIT 5;


-- name: q07_top_per_city
WITH ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city, row_num;


-- name: q08_usage_trend
WITH usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_avg_3m
    FROM monthly_usage
),
october_usage AS (
    SELECT
        subscriber_id,
        data_gb AS usage_oct_gb,
        previous_month_gb AS usage_sep_gb,
        CASE
            WHEN previous_month_gb IS NOT NULL
             AND previous_month_gb != 0
            THEN
                100.0 * (data_gb - previous_month_gb)
                / previous_month_gb
            ELSE NULL
        END AS usage_change_pct,
        moving_avg_3m AS usage_3m_avg_gb
    FROM usage_windows
    WHERE substr(month, 6, 2) = '10'
)
SELECT
    s.subscriber_id,
    ROUND(o.usage_oct_gb, 2) AS usage_oct_gb,
    ROUND(o.usage_sep_gb, 2) AS usage_sep_gb,
    ROUND(o.usage_change_pct, 2) AS usage_change_pct,
    ROUND(o.usage_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM subscribers s
LEFT JOIN october_usage o
    ON s.subscriber_id = o.subscriber_id
ORDER BY s.subscriber_id;


-- name: q09_features
WITH high_priority AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
      AND date(created_at) >= date(
          (SELECT MAX(date(created_at)) FROM tickets),
          '-90 days'
      )
    GROUP BY subscriber_id
),
ticket_features AS (
    SELECT
        t.subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(t.resolution_hours) AS avg_resolution_hours,
        (
            SELECT hp.high_priority_tickets
            FROM high_priority hp
            WHERE hp.subscriber_id = t.subscriber_id
        ) AS high_priority_tickets
    FROM tickets t
    WHERE date(t.created_at) >= date(
        (SELECT MAX(date(created_at)) FROM tickets),
        '-90 days'
    )
    GROUP BY t.subscriber_id
),
usage_features AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    tf.tickets_90d,
    ROUND(tf.avg_resolution_hours, 2) AS avg_resolution_hours,
    tf.high_priority_tickets,
    ROUND(
        CASE
            WHEN uf.previous_month_gb IS NOT NULL
             AND uf.previous_month_gb != 0
            THEN 100.0 * (uf.data_gb - uf.previous_month_gb)
                 / uf.previous_month_gb
            ELSE NULL
        END,
        2
    ) AS usage_change_pct,
    ROUND(uf.usage_3m_avg_gb, 2) AS usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans p
    ON s.plan_id = p.plan_id
LEFT JOIN ticket_features tf
    ON s.subscriber_id = tf.subscriber_id
LEFT JOIN usage_features uf
    ON s.subscriber_id = uf.subscriber_id
   AND substr(uf.month, 6, 2) = '10'
ORDER BY s.subscriber_id;