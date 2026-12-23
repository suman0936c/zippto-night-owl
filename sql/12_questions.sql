-- =============================================================================
-- Zippto Night Owl: The 12 Business Questions (DuckDB SQL)
-- =============================================================================
-- Database: data/processed/zippto.duckdb
-- Tables:
--   raw_orders            : Unmodified orders.csv (340,249 rows)
--   orders_clean          : Cleaned delivered orders with linked refunds,
--                           canonical city names, IST timestamps, test orders
--                           and duplicates removed (316,981 rows)
--   store_nights          : All 16 night-enabled stores x 56 nights (896 rows)
--   experiment_assignment : All 42,000 customers & experiment_group
--
-- Definitions:
--   Night        : hour IN (0, 1, 2, 3) IST (00:00:00 to 03:59:59 IST)
--   Day          : all other hours (06:00:00 to 23:59:59 IST; no 04-06 orders)
--   Since launch : created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
--   Net revenue  : 0.22 * (gmv - discount) + delivery_fee  (cost_sheet.json)
--   Night store  : Rs 2,300 per night-enabled store per night since launch
-- =============================================================================

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS delivered_orders_all_16w
FROM orders_clean;

-- Q2: What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.
SELECT
    RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank,
    city,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_gmv), 2) AS refunded_gmv,
    ROUND(SUM(net_gmv), 2) AS net_gmv
FROM orders_clean
WHERE since_launch = TRUE
GROUP BY city
ORDER BY city_rank;

-- Q3: What share of orders since launch are night orders (%)?
SELECT
    COUNT(*) AS total_orders_since_launch,
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_order_share_pct
FROM orders_clean
WHERE since_launch = TRUE;

-- Q4: What is the average order value (GMV) of night orders and of day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night (00-04 IST)' ELSE 'Day (06-24 IST)' END AS segment,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv,
    ROUND(AVG(net_gmv), 2) AS aov_net_gmv
FROM orders_clean
WHERE since_launch = TRUE
GROUP BY is_night
ORDER BY is_night DESC;

-- Q5: What is the on-time % (delivered within promised minutes) for night and day since launch?
SELECT
    CASE WHEN is_night THEN 'Night (00-04 IST)' ELSE 'Day (06-24 IST)' END AS segment,
    COUNT(*) AS orders,
    SUM(CASE WHEN delivered_minutes <= promised_minutes THEN 1 ELSE 0 END) AS on_time_orders,
    ROUND(100.0 * AVG(CASE WHEN delivered_minutes <= promised_minutes THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
FROM orders_clean
WHERE since_launch = TRUE
GROUP BY is_night
ORDER BY is_night DESC;

-- Q6: Contribution margin per order for night and day since launch
--     (net revenue after discounts, minus rider cost, packaging, and night store cost
--      including store-nights with no orders).
WITH store_cost_total AS (
    SELECT SUM(night_store_cost) AS total_night_store_cost
    FROM store_nights
)
SELECT
    CASE WHEN o.is_night THEN 'Night (00-04 IST)' ELSE 'Day (06-24 IST)' END AS segment,
    COUNT(*) AS orders,
    ROUND(SUM(o.net_revenue), 2) AS total_net_revenue,
    ROUND(SUM(o.rider_cost_per_order), 2) AS total_rider_cost,
    ROUND(SUM(o.packaging_cost), 2) AS total_packaging_cost,
    ROUND(CASE WHEN o.is_night THEN MAX(s.total_night_store_cost) ELSE 0 END, 2) AS total_night_store_cost,
    ROUND(
        SUM(o.cm_before_store) - CASE WHEN o.is_night THEN MAX(s.total_night_store_cost) ELSE 0 END,
        2
    ) AS total_cm,
    ROUND(
        (SUM(o.cm_before_store) - CASE WHEN o.is_night THEN MAX(s.total_night_store_cost) ELSE 0 END) / COUNT(*),
        2
    ) AS cm_per_order,
    ROUND(
        (SUM(o.cm_before_store_ref_adj) - CASE WHEN o.is_night THEN MAX(s.total_night_store_cost) ELSE 0 END) / COUNT(*),
        2
    ) AS cm_per_order_refund_adj
FROM orders_clean o
CROSS JOIN store_cost_total s
WHERE o.since_launch = TRUE
GROUP BY o.is_night
ORDER BY o.is_night DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_store_cost AS (
    SELECT city, SUM(night_store_cost) AS store_cost
    FROM store_nights
    GROUP BY city
)
SELECT
    o.city,
    COUNT(*) AS night_orders,
    ROUND(SUM(o.cm_before_store), 2) AS cm_before_store,
    ROUND(c.store_cost, 2) AS night_store_cost,
    ROUND(SUM(o.cm_before_store) - c.store_cost, 2) AS total_cm,
    ROUND((SUM(o.cm_before_store) - c.store_cost) / COUNT(*), 2) AS cm_per_night_order,
    ROUND(c.store_cost / COUNT(*), 2) AS store_cost_per_order
FROM orders_clean o
JOIN city_store_cost c ON o.city = c.city
WHERE o.since_launch = TRUE AND o.is_night = TRUE
GROUP BY o.city, c.store_cost
ORDER BY cm_per_night_order ASC;

-- Q8: Night repeat rate: of customers with >=1 night order since launch, what % placed 2 or more?
WITH cust_night AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM orders_clean
    WHERE since_launch = TRUE AND is_night = TRUE
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_night;

-- Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch.
SELECT
    CASE WHEN is_night THEN 'Night (00-04 IST)' ELSE 'Day (06-24 IST)' END AS segment,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_gmv), 2) AS refunded_gmv,
    ROUND(100.0 * SUM(refund_gmv) / SUM(gmv), 2) AS refund_rate_gmv_pct,
    ROUND(100.0 * AVG(CASE WHEN is_refunded THEN 1.0 ELSE 0.0 END), 2) AS refunded_order_pct
FROM orders_clean
WHERE since_launch = TRUE
GROUP BY is_night
ORDER BY is_night DESC;

-- Q10: How many duplicate order rows did you remove?
SELECT
    COUNT(*) AS raw_rows,
    COUNT(DISTINCT order_id) AS unique_order_ids,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_rows_removed
FROM raw_orders;

-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) AS raw_utc_rows,
    SUM(CASE WHEN source_system = 'legacy_pos' THEN 1 ELSE 0 END) AS legacy_pos_rows,
    SUM(CASE WHEN created_at LIKE '%Z' THEN 1 ELSE 0 END) AS trailing_z_rows
FROM raw_orders
WHERE source_system = 'legacy_pos' OR created_at LIKE '%Z';

-- Q12: Experiment: night orders per assigned user in free_delivery vs control since launch, and % lift.
WITH users AS (
    SELECT experiment_group, COUNT(*) AS assigned_users
    FROM experiment_assignment
    GROUP BY experiment_group
),
ord AS (
    SELECT experiment_group, COUNT(*) AS night_orders
    FROM orders_clean
    WHERE since_launch = TRUE AND is_night = TRUE
    GROUP BY experiment_group
),
rates AS (
    SELECT
        u.experiment_group,
        u.assigned_users,
        o.night_orders,
        o.night_orders::DOUBLE / u.assigned_users AS orders_per_user
    FROM users u
    JOIN ord o ON u.experiment_group = o.experiment_group
)
SELECT
    experiment_group,
    assigned_users,
    night_orders,
    ROUND(orders_per_user, 4) AS night_orders_per_user,
    ROUND(
        100.0 * (
            orders_per_user / (SELECT orders_per_user FROM rates WHERE experiment_group = 'control') - 1
        ),
        2
    ) AS lift_pct_vs_control
FROM rates
ORDER BY experiment_group;
