from pathlib import Path
from build_features import load_raw, build_order_level, make_dynamic_snapshots
from train_model import train

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
MODELS = ROOT / 'models'

PROCESSED.mkdir(parents=True, exist_ok=True)
raw = load_raw(RAW)
order_level = build_order_level(raw)
order_level.to_csv(PROCESSED / 'order_level_features.csv', index=False)
snapshots = make_dynamic_snapshots(order_level, offsets=(2, 5, 10))
snapshots.to_csv(PROCESSED / 'dynamic_snapshots.csv', index=False)
train(PROCESSED / 'dynamic_snapshots.csv', MODELS, PROCESSED)
