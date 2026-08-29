# Raw data

This directory is intentionally kept free of large source CSV files.

Download the **Brazilian E-Commerce Public Dataset by Olist** from Kaggle and place the following files here before running the training pipeline:

- `olist_customers_dataset.csv`
- `olist_geolocation_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `product_category_name_translation.csv`

The review table is retained as part of the source dataset but is deliberately excluded from model predictors because review information is generated after delivery and would introduce target leakage.
