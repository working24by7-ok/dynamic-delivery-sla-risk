from pathlib import Path
import numpy as np
import pandas as pd


def _mode_or_unknown(s):
    s = s.dropna()
    if s.empty:
        return 'unknown'
    m = s.mode()
    return str(m.iloc[0]) if not m.empty else str(s.iloc[0])


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_raw(raw_dir: str | Path):
    raw_dir = Path(raw_dir)
    return {
        'customers': pd.read_csv(raw_dir / 'olist_customers_dataset.csv'),
        'geolocation': pd.read_csv(raw_dir / 'olist_geolocation_dataset.csv'),
        'order_items': pd.read_csv(raw_dir / 'olist_order_items_dataset.csv'),
        'payments': pd.read_csv(raw_dir / 'olist_order_payments_dataset.csv'),
        'orders': pd.read_csv(raw_dir / 'olist_orders_dataset.csv'),
        'products': pd.read_csv(raw_dir / 'olist_products_dataset.csv'),
        'sellers': pd.read_csv(raw_dir / 'olist_sellers_dataset.csv'),
        'category_translation': pd.read_csv(raw_dir / 'product_category_name_translation.csv'),
    }


def build_order_level(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = raw['orders'].copy()
    customers = raw['customers'].copy()
    geolocation = raw['geolocation'].copy()
    items = raw['order_items'].copy()
    payments = raw['payments'].copy()
    products = raw['products'].copy()
    sellers = raw['sellers'].copy()
    translation = raw['category_translation'].copy()

    date_cols = [
        'order_purchase_timestamp', 'order_approved_at', 'order_delivered_carrier_date',
        'order_delivered_customer_date', 'order_estimated_delivery_date'
    ]
    for c in date_cols:
        orders[c] = pd.to_datetime(orders[c], errors='coerce')
    items['shipping_limit_date'] = pd.to_datetime(items['shipping_limit_date'], errors='coerce')

    geo = geolocation.groupby('geolocation_zip_code_prefix', as_index=False).agg(
        lat=('geolocation_lat', 'mean'),
        lng=('geolocation_lng', 'mean')
    )

    customers = customers.merge(
        geo.rename(columns={'geolocation_zip_code_prefix': 'customer_zip_code_prefix', 'lat': 'customer_lat', 'lng': 'customer_lng'}),
        on='customer_zip_code_prefix', how='left'
    )
    sellers = sellers.merge(
        geo.rename(columns={'geolocation_zip_code_prefix': 'seller_zip_code_prefix', 'lat': 'seller_lat', 'lng': 'seller_lng'}),
        on='seller_zip_code_prefix', how='left'
    )

    products = products.merge(translation, on='product_category_name', how='left')
    products['product_category_name_english'] = products['product_category_name_english'].fillna('unknown')

    item_detail = (
        items.merge(products, on='product_id', how='left')
             .merge(sellers, on='seller_id', how='left')
    )
    item_detail['product_volume_cm3'] = (
        item_detail['product_length_cm'] * item_detail['product_height_cm'] * item_detail['product_width_cm']
    )

    item_agg = item_detail.groupby('order_id').agg(
        item_count=('order_item_id', 'count'),
        product_count=('product_id', 'nunique'),
        seller_count=('seller_id', 'nunique'),
        total_price=('price', 'sum'),
        total_freight=('freight_value', 'sum'),
        avg_item_price=('price', 'mean'),
        total_weight_g=('product_weight_g', 'sum'),
        avg_weight_g=('product_weight_g', 'mean'),
        avg_volume_cm3=('product_volume_cm3', 'mean'),
        max_shipping_limit_date=('shipping_limit_date', 'max'),
        primary_category=('product_category_name_english', _mode_or_unknown),
        primary_seller_state=('seller_state', _mode_or_unknown),
        primary_seller_lat=('seller_lat', 'mean'),
        primary_seller_lng=('seller_lng', 'mean'),
    ).reset_index()

    pay_agg = payments.groupby('order_id').agg(
        total_payment_value=('payment_value', 'sum'),
        max_installments=('payment_installments', 'max'),
        payment_methods=('payment_type', 'nunique'),
        primary_payment_type=('payment_type', _mode_or_unknown),
    ).reset_index()

    df = (
        orders.merge(customers[[
            'customer_id', 'customer_state', 'customer_city', 'customer_lat', 'customer_lng'
        ]], on='customer_id', how='left')
        .merge(item_agg, on='order_id', how='left')
        .merge(pay_agg, on='order_id', how='left')
    )

    df['route_distance_km'] = haversine_km(
        df['customer_lat'], df['customer_lng'], df['primary_seller_lat'], df['primary_seller_lng']
    )
    df['same_state'] = (df['customer_state'] == df['primary_seller_state']).astype(int)
    df['freight_to_price_ratio'] = df['total_freight'] / df['total_price'].replace(0, np.nan)
    df['purchase_hour'] = df['order_purchase_timestamp'].dt.hour
    df['purchase_weekday'] = df['order_purchase_timestamp'].dt.day_name()
    df['purchase_month'] = df['order_purchase_timestamp'].dt.month
    df['weekend_purchase'] = df['order_purchase_timestamp'].dt.dayofweek.isin([5, 6]).astype(int)
    df['promised_window_days'] = (
        df['order_estimated_delivery_date'] - df['order_purchase_timestamp']
    ).dt.total_seconds() / 86400
    df['shipping_limit_days'] = (
        df['max_shipping_limit_date'] - df['order_purchase_timestamp']
    ).dt.total_seconds() / 86400

    return df


def make_dynamic_snapshots(order_level: pd.DataFrame, offsets=(1, 3, 5, 7, 10, 14)) -> pd.DataFrame:
    df = order_level.copy()
    df = df[
        df['order_delivered_customer_date'].notna() &
        df['order_estimated_delivery_date'].notna() &
        df['order_purchase_timestamp'].notna()
    ].copy()
    df['late_delivery'] = (
        df['order_delivered_customer_date'] > df['order_estimated_delivery_date']
    ).astype(int)

    static_cols = [
        'order_id', 'order_purchase_timestamp', 'order_approved_at', 'order_delivered_carrier_date',
        'order_estimated_delivery_date', 'order_delivered_customer_date', 'late_delivery',
        'customer_state', 'primary_seller_state', 'primary_category', 'primary_payment_type',
        'item_count', 'product_count', 'seller_count', 'total_price', 'total_freight',
        'avg_item_price', 'total_weight_g', 'avg_weight_g', 'avg_volume_cm3',
        'total_payment_value', 'max_installments', 'payment_methods', 'route_distance_km',
        'same_state', 'freight_to_price_ratio', 'purchase_hour', 'purchase_weekday',
        'purchase_month', 'weekend_purchase', 'promised_window_days', 'shipping_limit_days',
        'max_shipping_limit_date'
    ]
    df = df[static_cols]

    snapshots = []
    for days in offsets:
        snap = df.copy()
        snap['snapshot_time'] = snap['order_purchase_timestamp'] + pd.to_timedelta(days, unit='D')
        active_mask = (
            (snap['snapshot_time'] < snap['order_delivered_customer_date']) &
            (snap['snapshot_time'] < snap['order_estimated_delivery_date'])
        )
        snap = snap[active_mask].copy()
        if snap.empty:
            continue

        snap['days_since_purchase'] = days
        snap['days_until_sla'] = (
            snap['order_estimated_delivery_date'] - snap['snapshot_time']
        ).dt.total_seconds() / 86400
        snap['approved_by_snapshot'] = (
            snap['order_approved_at'].notna() & (snap['order_approved_at'] <= snap['snapshot_time'])
        ).astype(int)
        snap['carrier_handoff_by_snapshot'] = (
            snap['order_delivered_carrier_date'].notna() &
            (snap['order_delivered_carrier_date'] <= snap['snapshot_time'])
        ).astype(int)
        snap['days_since_carrier_handoff'] = np.where(
            snap['carrier_handoff_by_snapshot'].eq(1),
            (snap['snapshot_time'] - snap['order_delivered_carrier_date']).dt.total_seconds() / 86400,
            0.0
        )
        snap['days_until_shipping_limit'] = (
            snap['max_shipping_limit_date'] - snap['snapshot_time']
        ).dt.total_seconds() / 86400
        snap['shipping_limit_missed'] = (
            snap['max_shipping_limit_date'].notna() &
            (snap['snapshot_time'] > snap['max_shipping_limit_date']) &
            snap['carrier_handoff_by_snapshot'].eq(0)
        ).astype(int)
        snap['current_stage'] = np.select(
            [snap['carrier_handoff_by_snapshot'].eq(1), snap['approved_by_snapshot'].eq(1)],
            ['Shipped', 'Processing'],
            default='Created'
        )
        snapshots.append(snap)

    out = pd.concat(snapshots, ignore_index=True)
    out = out.sort_values(['order_purchase_timestamp', 'order_id', 'snapshot_time']).reset_index(drop=True)
    return out


MODEL_FEATURES = [
    'customer_state', 'primary_seller_state', 'primary_category', 'primary_payment_type',
    'current_stage', 'purchase_weekday',
    'item_count', 'product_count', 'seller_count', 'total_price', 'total_freight',
    'avg_item_price', 'total_weight_g', 'avg_weight_g', 'avg_volume_cm3',
    'total_payment_value', 'max_installments', 'payment_methods', 'route_distance_km',
    'same_state', 'freight_to_price_ratio', 'purchase_hour', 'purchase_month',
    'weekend_purchase', 'promised_window_days', 'shipping_limit_days',
    'days_since_purchase', 'days_until_sla', 'approved_by_snapshot',
    'carrier_handoff_by_snapshot', 'days_since_carrier_handoff',
    'days_until_shipping_limit', 'shipping_limit_missed'
]

CATEGORICAL_FEATURES = [
    'customer_state', 'primary_seller_state', 'primary_category', 'primary_payment_type',
    'current_stage', 'purchase_weekday'
]
NUMERIC_FEATURES = [c for c in MODEL_FEATURES if c not in CATEGORICAL_FEATURES]
