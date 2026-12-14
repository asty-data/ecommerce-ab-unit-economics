-- SQL-витрина юнит-экономики и продуктовой воронки (ClickHouse / PostgreSQL / Apache Superset)
-- Источник: Olist E-Commerce (orders, order_items, customers)

WITH delivered_orders AS (
    SELECT
        o.order_id,
        c.customer_unique_id,
        c.customer_state AS state,
        DATE_TRUNC('month', o.order_purchase_timestamp) AS order_month,
        SUM(i.price) AS gmv,
        SUM(i.freight_value) AS freight,
        SUM(i.price + i.freight_value) AS total_paid
    FROM olist_orders o
    JOIN olist_order_items i ON o.order_id = i.order_id
    JOIN olist_customers c ON o.customer_id = c.customer_id
    WHERE o.order_status = 'delivered'
    GROUP BY 1, 2, 3, 4
),
user_cohorts AS (
    SELECT
        customer_unique_id,
        MIN(order_month) AS cohort_month,
        COUNT(DISTINCT order_id) AS lifetime_orders,
        SUM(gmv) AS lifetime_gmv
    FROM delivered_orders
    GROUP BY 1
)
SELECT
    d.state,
    COUNT(DISTINCT d.order_id) AS delivered_orders,
    COUNT(DISTINCT d.customer_unique_id) AS unique_buyers,
    ROUND(AVG(d.gmv), 2) AS aov_gmv,
    ROUND(AVG(d.freight), 2) AS avg_freight,
    ROUND(100.0 * SUM(d.freight) / NULLIF(SUM(d.total_paid), 0), 1) AS freight_share_pct,
    ROUND(SUM(d.gmv) / NULLIF(COUNT(DISTINCT d.customer_unique_id), 0), 2) AS ltv_gmv,
    ROUND(0.20 * SUM(d.gmv) / NULLIF(COUNT(DISTINCT d.customer_unique_id), 0), 2) AS max_cac_at_20pct_margin,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN u.lifetime_orders >= 2 THEN d.customer_unique_id END)
          / NULLIF(COUNT(DISTINCT d.customer_unique_id), 0), 2) AS repeat_buyer_rate_pct
FROM delivered_orders d
JOIN user_cohorts u ON d.customer_unique_id = u.customer_unique_id
GROUP BY d.state
ORDER BY delivered_orders DESC;
