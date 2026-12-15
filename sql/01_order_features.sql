-- One row per delivered order: target, platform estimate, and order-level features
CREATE SCHEMA IF NOT EXISTS features;

CREATE OR REPLACE VIEW features.order_delivery AS
WITH regions (state, region) AS (
    VALUES
        ('AC', 'North'), ('AP', 'North'), ('AM', 'North'), ('PA', 'North'),
        ('RO', 'North'), ('RR', 'North'), ('TO', 'North'),
        ('AL', 'Northeast'), ('BA', 'Northeast'), ('CE', 'Northeast'), ('MA', 'Northeast'),
        ('PB', 'Northeast'), ('PE', 'Northeast'), ('PI', 'Northeast'), ('RN', 'Northeast'),
        ('SE', 'Northeast'),
        ('DF', 'Center-West'), ('GO', 'Center-West'), ('MT', 'Center-West'), ('MS', 'Center-West'),
        ('ES', 'Southeast'), ('MG', 'Southeast'), ('RJ', 'Southeast'), ('SP', 'Southeast'),
        ('PR', 'South'), ('RS', 'South'), ('SC', 'South')
),
items AS (
    SELECT
        oi.order_id,
        COUNT(*)                     AS n_items,
        COUNT(DISTINCT oi.seller_id) AS n_sellers,
        MIN(oi.seller_id)            AS seller_id,
        SUM(oi.price)                AS total_price,
        SUM(oi.freight_value)        AS total_freight,
        SUM(p.product_weight_g)      AS total_weight_g,
        SUM(p.product_length_cm * p.product_height_cm * p.product_width_cm) AS total_volume_cm3
    FROM raw.order_items oi
    LEFT JOIN raw.products p ON p.product_id = oi.product_id
    GROUP BY oi.order_id
)
SELECT
    o.order_id,
    o.order_purchase_timestamp AS purchase_ts,
    EXTRACT(EPOCH FROM o.order_delivered_customer_date - o.order_purchase_timestamp) / 86400.0 AS delivery_days,
    EXTRACT(EPOCH FROM o.order_estimated_delivery_date - o.order_purchase_timestamp) / 86400.0 AS estimated_days,
    c.customer_state,
    s.seller_state,
    (c.customer_state = s.seller_state) AS same_state,
    i.n_items,
    i.n_sellers,
    i.total_price,
    i.total_freight,
    i.total_weight_g,
    i.total_volume_cm3,
    EXTRACT(ISODOW FROM o.order_purchase_timestamp) AS purchase_dow,
    EXTRACT(MONTH FROM o.order_purchase_timestamp)  AS purchase_month,
    cr.region AS customer_region,
    sr.region AS seller_region
FROM raw.orders o
JOIN raw.customers c ON c.customer_id = o.customer_id
JOIN items i         ON i.order_id = o.order_id
JOIN raw.sellers s   ON s.seller_id = i.seller_id
LEFT JOIN regions cr ON cr.state = c.customer_state
LEFT JOIN regions sr ON sr.state = s.seller_state
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL;