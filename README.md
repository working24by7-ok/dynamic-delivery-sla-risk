# Dynamic Delivery Delay & SLA Risk Prediction

An end-to-end machine learning system for proactively identifying active e-commerce orders that are at risk of missing their promised delivery date.

## Live Application

Explore the deployed Streamlit application:

[Launch Dynamic Delivery Delay & SLA Risk Prediction](https://dynamic-delivery-sla-risk.streamlit.app)

## Business problem

Delivery teams usually learn about an SLA breach after the promised date has already been missed. This project reframes the problem as an operational risk-ranking task:

> **Which currently active orders are most likely to miss their promised delivery date?**

The system estimates an SLA-breach probability for an order using only information that would have been available at the prediction timestamp. The resulting risk score can be used to prioritize operational review, courier escalation, seller follow-up, shipment acceleration, or proactive customer communication.

## Project highlights

- Relational data integration across orders, items, products, sellers, customers, payments and geolocation.
- Leakage-safe target construction using actual versus promised delivery dates.
- Dynamic order snapshots generated before both actual delivery and the promised SLA date.
- Operational features such as days elapsed, days remaining to SLA, carrier-handoff state and shipping-limit pressure.
- Seller/customer geography and approximate route-distance features.
- Chronological train/validation/test splitting at the **order level** before modeling.
- Logistic Regression and XGBoost comparison using imbalance-aware metrics.
- Business-oriented ranking metric: percentage of eventual SLA breaches captured in the highest-risk 10% of snapshots.
- Streamlit application with an operations dashboard, risk monitor, individual predictor and model-performance view.

## Application Preview

### Operations Dashboard

![Operations Dashboard](assets/operations_dashboard.png)

### SLA Risk Monitor

![SLA Risk Monitor](assets/sla_risk_monitor.png)

### Individual Risk Predictor

![Individual Risk Predictor](assets/individual_risk_predictor.png)

## Dataset

The project uses the **Brazilian E-Commerce Public Dataset by Olist**, containing approximately 100,000 anonymized orders and multiple related tables covering customers, sellers, products, payments, order items, delivery timestamps and geography.

The raw files are not committed because they are large and publicly reproducible. See `data/raw/README.md` for the expected files and placement.

### Leakage policy

`order_delivered_customer_date` is used only to construct the historical target. Review fields are not used as predictors because they are generated after delivery. Timestamp-dependent operational features are exposed to a snapshot only when the event had already occurred by that snapshot time.

## Dynamic snapshot design

A completed historical order is represented at several points while it would still have been active. For example, an order can contribute snapshots on Day 2, Day 5 and Day 10 after purchase, provided the snapshot is still before both final delivery and the promised delivery date.

At each snapshot, the model can know information such as:

- days since purchase;
- days until promised delivery;
- whether approval has occurred;
- whether the parcel has been handed to the carrier;
- days since carrier handoff;
- shipping-limit pressure;
- order value, freight, item count and weight;
- customer/seller state and approximate route distance;
- product category and payment characteristics.

It cannot know the final delivery timestamp or any post-delivery review information.

## Model development

The positive class is relatively uncommon, making raw accuracy a poor primary metric. Models are therefore compared using ROC-AUC, PR-AUC, precision, recall, F1 and top-decile risk capture.

The final model was selected from chronological validation performance rather than algorithm complexity. In the packaged run, **Logistic Regression** produced the stronger validation PR-AUC and was selected as the production model.

### Packaged test-period performance

| Metric | Result |
|---|---:|
| ROC-AUC | 0.788 |
| PR-AUC | 0.254 |
| Recall | 69.4% |
| Precision | 16.6% |
| F1 | 0.268 |
| SLA breaches captured in top-risk 10% | 35.3% |

Because SLA breaches represent a minority of historical deliveries, the project prioritizes ranking quality and breach capture rather than raw accuracy. At the selected operating threshold, the model identifies approximately 69% of eventual SLA breaches, while the highest-risk 10% of snapshots contain over one-third of all observed SLA breaches in the held-out test period.

The selected operating threshold is `0.62`, chosen on the validation period by maximizing F1. Threshold selection is deliberately separated from the final test period.

## Repository structure

```text
dynamic-delivery-sla-risk/
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
│       ├── demo_active_orders.csv
│       ├── feature_importance.csv
│       └── model_metrics.json
├── models/
│   ├── model_metadata.json
│   └── sla_risk_model.joblib
├── notebooks/
│   └── dynamic_delivery_sla_risk_analysis.ipynb
├── src/
│   ├── build_features.py
│   ├── train_model.py
│   └── run_pipeline.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Run the Streamlit application

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The packaged app uses the trained model and compact demonstration assets already included in the repository.

## Reproduce training from raw data

1. Download the Olist source CSVs and place them in `data/raw/` as described in `data/raw/README.md`.
2. Install dependencies.
3. Run:

```bash
PYTHONPATH=src python src/run_pipeline.py
```

The pipeline builds the order-level feature table, generates dynamic snapshots, performs temporal model evaluation, saves the selected model and refreshes the processed app assets.

## Operational interpretation

The model is intended as a prioritization layer rather than a binary replacement for logistics operations. A high score indicates that an order resembles historical active-order states that ultimately breached their promised delivery date. In practice, the score can be combined with intervention cost, customer importance, courier capacity and operational rules to determine the appropriate action.

## Technology

Python · Pandas · NumPy · scikit-learn · XGBoost · Streamlit · Joblib
