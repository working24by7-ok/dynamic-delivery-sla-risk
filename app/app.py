from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models' / 'sla_risk_model.joblib'
META_PATH = ROOT / 'models' / 'model_metadata.json'
DEMO_PATH = ROOT / 'data' / 'processed' / 'demo_active_orders.csv'
IMPORTANCE_PATH = ROOT / 'data' / 'processed' / 'feature_importance.csv'

st.set_page_config(page_title='Delivery SLA Risk Intelligence', page_icon='📦', layout='wide')

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_assets():
    demo = pd.read_csv(DEMO_PATH, parse_dates=['snapshot_time'])
    importance = pd.read_csv(IMPORTANCE_PATH)
    meta = json.loads(META_PATH.read_text())
    return demo, importance, meta

model = load_model()
demo, importance, meta = load_assets()

st.title('📦 Dynamic Delivery Delay & SLA Risk Prediction')
st.caption('Proactive operational intelligence for identifying active orders at risk of missing promised delivery dates.')

page = st.sidebar.radio('Navigate', ['Operations Dashboard', 'SLA Risk Monitor', 'Individual Risk Predictor', 'Model Performance'])


def risk_label(p):
    if p >= 0.75: return 'Critical'
    if p >= 0.50: return 'High'
    if p >= 0.25: return 'Medium'
    return 'Low'

if page == 'Operations Dashboard':
    st.subheader('Operations Overview')
    total = len(demo)
    critical = int((demo.risk_probability >= .75).sum())
    high = int(((demo.risk_probability >= .50) & (demo.risk_probability < .75)).sum())
    approaching = int((demo.days_until_sla <= 3).sum())
    avg_risk = demo.risk_probability.mean()

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric('Active Orders', f'{total:,}')
    c2.metric('Critical Risk', f'{critical:,}')
    c3.metric('High Risk', f'{high:,}')
    c4.metric('≤ 3 Days to SLA', f'{approaching:,}')
    c5.metric('Average Risk', f'{avg_risk:.1%}')

    left,right = st.columns(2)
    with left:
        st.markdown('#### Risk Distribution')
        counts = demo.risk_level.value_counts().reindex(['Low','Medium','High','Critical']).fillna(0)
        st.bar_chart(counts)
    with right:
        st.markdown('#### Average Risk by Current Stage')
        stage = demo.groupby('current_stage')['risk_probability'].mean().sort_values(ascending=False)
        st.bar_chart(stage)

    st.markdown('#### Highest-Risk Orders')
    view = demo.sort_values('risk_probability', ascending=False).head(15).copy()
    view['risk_probability'] = view['risk_probability'].map(lambda x: f'{x:.1%}')
    st.dataframe(view[['order_id','current_stage','days_since_purchase','days_until_sla','customer_state','primary_category','risk_probability','risk_level']], use_container_width=True, hide_index=True)

elif page == 'SLA Risk Monitor':
    st.subheader('SLA Risk Monitor')
    col1,col2,col3 = st.columns(3)
    with col1:
        risk_filter = st.multiselect('Risk level', ['Low','Medium','High','Critical'], default=['High','Critical'])
    with col2:
        stage_filter = st.multiselect('Current stage', sorted(demo.current_stage.dropna().unique()), default=sorted(demo.current_stage.dropna().unique()))
    with col3:
        max_days = st.slider('Maximum days until SLA', 0, 30, 10)

    filtered = demo[
        demo.risk_level.isin(risk_filter) &
        demo.current_stage.isin(stage_filter) &
        (demo.days_until_sla <= max_days)
    ].sort_values('risk_probability', ascending=False).copy()
    st.caption(f'{len(filtered):,} orders match the current filters.')
    filtered['risk_probability'] = filtered['risk_probability'].map(lambda x: f'{x:.1%}')
    st.dataframe(filtered[['order_id','snapshot_time','current_stage','days_since_purchase','days_until_sla','customer_state','primary_seller_state','primary_category','total_price','route_distance_km','risk_probability','risk_level']], use_container_width=True, hide_index=True)

elif page == 'Individual Risk Predictor':
    st.subheader('Individual Order SLA Risk')
    st.write('Adjust the current order characteristics to estimate the probability of a future SLA breach.')

    states = sorted(set(demo.customer_state.dropna().astype(str)) | set(demo.primary_seller_state.dropna().astype(str)))
    categories = sorted(demo.primary_category.dropna().astype(str).unique())
    payments = sorted(demo.primary_payment_type.dropna().astype(str).unique())

    a,b,c = st.columns(3)
    with a:
        customer_state = st.selectbox('Customer state', states, index=states.index('SP') if 'SP' in states else 0)
        seller_state = st.selectbox('Seller state', states, index=states.index('SP') if 'SP' in states else 0)
        category = st.selectbox('Product category', categories)
        payment = st.selectbox('Payment type', payments)
    with b:
        stage = st.selectbox('Current stage', ['Created','Processing','Shipped'], index=1)
        days_since_purchase = st.slider('Days since purchase', 1, 20, 5)
        days_until_sla = st.slider('Days until promised delivery', 1, 30, 8)
        route_distance = st.number_input('Route distance (km)', min_value=0.0, value=500.0, step=50.0)
    with c:
        total_price = st.number_input('Order value', min_value=1.0, value=150.0, step=10.0)
        freight = st.number_input('Freight value', min_value=0.0, value=25.0, step=5.0)
        item_count = st.number_input('Item count', min_value=1, value=1, step=1)
        weight = st.number_input('Total weight (g)', min_value=0.0, value=1500.0, step=100.0)

    handed = 1 if stage == 'Shipped' else 0
    approved = 0 if stage == 'Created' else 1
    record = {
        'customer_state': customer_state,
        'primary_seller_state': seller_state,
        'primary_category': category,
        'primary_payment_type': payment,
        'current_stage': stage,
        'purchase_weekday': 'Monday',
        'item_count': item_count,
        'product_count': item_count,
        'seller_count': 1,
        'total_price': total_price,
        'total_freight': freight,
        'avg_item_price': total_price / max(item_count,1),
        'total_weight_g': weight,
        'avg_weight_g': weight / max(item_count,1),
        'avg_volume_cm3': 12000.0,
        'total_payment_value': total_price + freight,
        'max_installments': 1,
        'payment_methods': 1,
        'route_distance_km': route_distance,
        'same_state': int(customer_state == seller_state),
        'freight_to_price_ratio': freight / max(total_price,1),
        'purchase_hour': 14,
        'purchase_month': 6,
        'weekend_purchase': 0,
        'promised_window_days': days_since_purchase + days_until_sla,
        'shipping_limit_days': 5.0,
        'days_since_purchase': days_since_purchase,
        'days_until_sla': days_until_sla,
        'approved_by_snapshot': approved,
        'carrier_handoff_by_snapshot': handed,
        'days_since_carrier_handoff': max(0.0, days_since_purchase - 3.0) if handed else 0.0,
        'days_until_shipping_limit': 5.0 - days_since_purchase,
        'shipping_limit_missed': int(stage != 'Shipped' and days_since_purchase > 5),
    }
    if st.button('Calculate SLA Risk', type='primary'):
        proba = float(model.predict_proba(pd.DataFrame([record]))[:,1][0])
        level = risk_label(proba)
        st.metric('Predicted SLA Breach Probability', f'{proba:.1%}')
        st.markdown(f'**Risk level: {level}**')
        if level in ['Critical','High']:
            st.warning('This order should be prioritized for operational review or intervention.')
        elif level == 'Medium':
            st.info('This order warrants monitoring as the promised delivery date approaches.')
        else:
            st.success('Current characteristics indicate comparatively low SLA breach risk.')

else:
    st.subheader('Model Performance')
    tm = meta['test_metrics']
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric('ROC-AUC', f"{tm['roc_auc']:.3f}")
    c2.metric('PR-AUC', f"{tm['pr_auc']:.3f}")
    c3.metric('Recall', f"{tm['recall']:.1%}")
    c4.metric('Precision', f"{tm['precision']:.1%}")
    c5.metric('Top 10% Capture', f"{tm['top_10pct_capture']:.1%}")

    st.markdown('#### Validation Model Comparison')
    comp = pd.DataFrame(meta['validation_comparison']).T[['roc_auc','pr_auc','precision','recall','f1','top_10pct_capture']]
    st.dataframe(comp, use_container_width=True)

    st.markdown('#### Most Influential Model Features')
    if not importance.empty:
        fi = importance.head(15).set_index('feature')['importance']
        st.bar_chart(fi)

    st.markdown('#### Evaluation Design')
    st.write(
        'Orders were split chronologically before snapshot generation into training, validation and test periods. '
        'This prevents snapshots from the same order appearing in multiple splits and better represents deployment, '
        'where older operational history is used to score newer orders.'
    )
    st.write(f"Selected model: **{meta['model_name']}** · Operating threshold: **{meta['threshold']:.2f}**")
