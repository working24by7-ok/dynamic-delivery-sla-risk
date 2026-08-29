from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from xgboost import XGBClassifier

from build_features import MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def top_k_capture(y_true, proba, k=0.10):
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    n = max(1, int(len(y_true) * k))
    idx = np.argsort(proba)[::-1][:n]
    positives = y_true.sum()
    return float(y_true[idx].sum() / positives) if positives else 0.0


def metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        'roc_auc': round(float(roc_auc_score(y_true, proba)), 4),
        'pr_auc': round(float(average_precision_score(y_true, proba)), 4),
        'precision': round(float(precision_score(y_true, pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_true, pred, zero_division=0)), 4),
        'f1': round(float(f1_score(y_true, pred, zero_division=0)), 4),
        'top_10pct_capture': round(top_k_capture(y_true, proba, 0.10), 4),
        'confusion_matrix': confusion_matrix(y_true, pred).tolist(),
    }


def choose_threshold(y_true, proba):
    # Favor operational recall while retaining useful precision.
    best = (0.5, -1)
    for t in np.arange(0.15, 0.71, 0.01):
        pred = (proba >= t).astype(int)
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred, zero_division=0)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best[1]:
            best = (float(t), float(score))
    return round(best[0], 2)


def train(snapshot_csv, model_dir, output_dir):
    model_dir = Path(model_dir); model_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(snapshot_csv, parse_dates=['order_purchase_timestamp', 'snapshot_time'])

    # Time-based split at the order level to avoid leakage across snapshots.
    orders = (df[['order_id', 'order_purchase_timestamp']]
              .drop_duplicates('order_id')
              .sort_values('order_purchase_timestamp'))
    q70 = orders['order_purchase_timestamp'].quantile(0.70)
    q85 = orders['order_purchase_timestamp'].quantile(0.85)

    train_ids = set(orders.loc[orders['order_purchase_timestamp'] <= q70, 'order_id'])
    val_ids = set(orders.loc[(orders['order_purchase_timestamp'] > q70) & (orders['order_purchase_timestamp'] <= q85), 'order_id'])
    test_ids = set(orders.loc[orders['order_purchase_timestamp'] > q85, 'order_id'])

    train_df = df[df.order_id.isin(train_ids)].copy()
    val_df = df[df.order_id.isin(val_ids)].copy()
    test_df = df[df.order_id.isin(test_ids)].copy()

    X_train, y_train = train_df[MODEL_FEATURES], train_df['late_delivery']
    X_val, y_val = val_df[MODEL_FEATURES], val_df['late_delivery']
    X_test, y_test = test_df[MODEL_FEATURES], test_df['late_delivery']

    numeric_lr = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    pre_lr = ColumnTransformer([
        ('num', numeric_lr, NUMERIC_FEATURES),
        ('cat', categorical, CATEGORICAL_FEATURES)
    ])
    logistic = Pipeline([
        ('preprocessor', pre_lr),
        ('model', LogisticRegression(max_iter=700, class_weight='balanced', solver='liblinear'))
    ])
    logistic.fit(X_train, y_train)
    log_val = logistic.predict_proba(X_val)[:, 1]

    numeric_xgb = Pipeline([('imputer', SimpleImputer(strategy='median'))])
    categorical_xgb = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    pre_xgb = ColumnTransformer([
        ('num', numeric_xgb, NUMERIC_FEATURES),
        ('cat', categorical_xgb, CATEGORICAL_FEATURES)
    ])
    scale_pos_weight = max(1.0, float((y_train == 0).sum() / (y_train == 1).sum()))
    xgb = Pipeline([
        ('preprocessor', pre_xgb),
        ('model', XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85,
            objective='binary:logistic', eval_metric='logloss',
            scale_pos_weight=scale_pos_weight,
            random_state=42, n_jobs=4, reg_lambda=2.0
        ))
    ])
    xgb.fit(X_train, y_train)
    xgb_val = xgb.predict_proba(X_val)[:, 1]

    comparison = {
        'logistic_regression_validation': metrics(y_val, log_val, threshold=0.5),
        'xgboost_validation': metrics(y_val, xgb_val, threshold=0.5)
    }
    final_model = xgb if comparison['xgboost_validation']['pr_auc'] >= comparison['logistic_regression_validation']['pr_auc'] else logistic
    final_name = 'XGBoost' if final_model is xgb else 'Logistic Regression'
    val_proba = xgb_val if final_model is xgb else log_val
    threshold = choose_threshold(y_val, val_proba)

    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_metrics = metrics(y_test, test_proba, threshold=threshold)

    joblib.dump(final_model, model_dir / 'sla_risk_model.joblib', compress=3)
    metadata = {
        'model_name': final_name,
        'threshold': threshold,
        'features': MODEL_FEATURES,
        'train_orders': len(train_ids), 'validation_orders': len(val_ids), 'test_orders': len(test_ids),
        'train_snapshots': len(train_df), 'validation_snapshots': len(val_df), 'test_snapshots': len(test_df),
        'validation_comparison': comparison,
        'threshold_strategy': 'Validation-set F1 maximization',
        'test_metrics': test_metrics,
        'late_rate_train': round(float(y_train.mean()), 4),
        'late_rate_test': round(float(y_test.mean()), 4),
        'split_dates': {'train_end': str(q70), 'validation_end': str(q85)}
    }
    with open(model_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    pp = final_model.named_steps['preprocessor']
    names = pp.get_feature_names_out()
    if final_name == 'XGBoost':
        imp = final_model.named_steps['model'].feature_importances_
    else:
        imp = np.abs(final_model.named_steps['model'].coef_[0])
    fi = pd.DataFrame({'feature': names, 'importance': imp}).sort_values('importance', ascending=False)
    fi.to_csv(output_dir / 'feature_importance.csv', index=False)

    demo = test_df.sort_values('snapshot_time').groupby('order_id').tail(1).copy()
    demo = demo.sample(min(1500, len(demo)), random_state=42)
    demo['risk_probability'] = final_model.predict_proba(demo[MODEL_FEATURES])[:, 1]
    demo['risk_level'] = pd.cut(
        demo['risk_probability'], bins=[-0.01, 0.25, 0.50, 0.75, 1.0],
        labels=['Low', 'Medium', 'High', 'Critical']
    ).astype(str)
    demo_cols = ['order_id', 'snapshot_time', 'current_stage', 'days_since_purchase', 'days_until_sla',
                 'customer_state', 'primary_seller_state', 'primary_category', 'total_price',
                 'total_freight', 'route_distance_km', 'risk_probability', 'risk_level', 'late_delivery']
    demo[demo_cols].to_csv(output_dir / 'demo_active_orders.csv', index=False)

    with open(output_dir / 'model_metrics.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--snapshots', required=True)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    train(args.snapshots, args.model_dir, args.output_dir)
