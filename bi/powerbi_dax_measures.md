# Power BI — DAX-меры и модель данных для дашборда юнит-экономики

Модель данных (звезда):
- Таблица фактов: `fact_orders` (`order_id`, `customer_unique_id`, `order_date`, `state`, `gmv`, `freight`, `status`)
- Справочники: `dim_calendar` (`date`, `month`, `quarter`, `year`), `dim_customers` (`customer_unique_id`, `cohort_month`, `state`)

## Основные DAX-меры

```dax
GMV = SUM(fact_orders[gmv])

Delivered Orders =
CALCULATE(
    DISTINCTCOUNT(fact_orders[order_id]),
    fact_orders[status] = "delivered"
)

Unique Buyers =
CALCULATE(
    DISTINCTCOUNT(fact_orders[customer_unique_id]),
    fact_orders[status] = "delivered"
)

AOV = DIVIDE([GMV], [Delivered Orders], 0)

Freight Share % =
DIVIDE(
    SUM(fact_orders[freight]),
    SUM(fact_orders[gmv]) + SUM(fact_orders[freight]),
    0
)

LTV (GMV per Buyer) = DIVIDE([GMV], [Unique Buyers], 0)

Max CAC (20% Margin) = [LTV (GMV per Buyer)] * 0.20

Repeat Buyers =
CALCULATE(
    COUNTROWS(
        FILTER(
            VALUES(fact_orders[customer_unique_id]),
            [Delivered Orders] >= 2
        )
    )
)

Repeat Rate % = DIVIDE([Repeat Buyers], [Unique Buyers], 0)
```
