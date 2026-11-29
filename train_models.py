"""
Train and save ML models for FDM 3D Printing prediction.
Run this ONCE to generate the models/ directory.
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "3d printing parametres dataset.xlsx")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load & clean ───────────────────────────────────────────────────────────────
df = pd.read_excel(DATA_PATH)

# Standardise column names (the Speed column has zero-width spaces)
df.columns = [c.strip().replace('\u200b', '').replace('  ', ' ') for c in df.columns]

# Normalise categorical columns
df['Printer Type'] = df['Printer Type'].str.strip().str.lower()
df['Material']     = df['Material'].str.strip()
df['Infill Pattern'] = df['Infill Pattern'].str.strip().str.lower()

# Canonical infill names
pattern_map = {
    'zig zag': 'zigzag',
    'triangles': 'triangles',
    'grid': 'grid',
    'lines': 'lines',
    'cubic': 'cubic',
    'quarter cubic': 'quarter cubic',
    'cross': 'cross',
    'gyroid': 'gyroid',
    'cubic subdivision': 'cubic subdivision',
    'tri hexagon': 'tri-hexagon',
    'lightning': 'lightning',
    'cross3d': 'cross3d',
    'concentric': 'concentric',
    'octet': 'octet',
}
df['Infill Pattern'] = df['Infill Pattern'].map(lambda x: pattern_map.get(x, x))

# ── Feature / target split ─────────────────────────────────────────────────────
INPUT_COLS = [
    'Printer Type',
    'Material',
    'Layer Thickness (mm)',
    'Infill Density (%)',
    'Infill Pattern',
    'Speed (mm/s)',
    'Width (mm)',
    'Thickness (mm)',
]

TARGET_COLS = [
    'Roughness AVG',
    'Hardness AVG',
    'Peak Load (N)',
    'Peak Stress (kPa)',
    'Strain at Break (mm/mm)',
    'Modulus (MPa)',
]

# Drop rows where ALL targets are NaN
df_model = df.dropna(subset=[c for c in TARGET_COLS if c != 'Strain at Break (mm/mm)']).copy()

# ── Encode categoricals ────────────────────────────────────────────────────────
cat_cols = ['Printer Type', 'Material', 'Infill Pattern']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_model[col + '_enc'] = le.fit_transform(df_model[col].astype(str))
    encoders[col] = le

num_cols = ['Layer Thickness (mm)', 'Infill Density (%)', 'Speed (mm/s)', 'Width (mm)', 'Thickness (mm)']
feature_cols = [c + '_enc' for c in cat_cols] + num_cols

X = df_model[feature_cols].values

metrics_all = {}
models = {}

for target in TARGET_COLS:
    subset = df_model.dropna(subset=[target])
    Xs = subset[feature_cols].values
    y  = subset[target].values

    X_train, X_test, y_train, y_test = train_test_split(Xs, y, test_size=0.2, random_state=42)

    # Stacking: GBR + RF → Ridge meta-learner  (mimics paper's HMQ-ES-Stack-GBR)
    base = [
        ('gbr', GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.08, random_state=42)),
        ('rf',  RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)),
    ]
    model = StackingRegressor(estimators=base, final_estimator=Ridge(), cv=5, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    metrics_all[target] = {'R2': round(r2, 4), 'MAE': round(mae, 4), 'RMSE': round(rmse, 4)}
    models[target] = model
    print(f"[{target}]  R²={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

# ── Save ───────────────────────────────────────────────────────────────────────
joblib.dump(encoders,    os.path.join(MODEL_DIR, 'encoders.pkl'))
joblib.dump(models,      os.path.join(MODEL_DIR, 'models.pkl'))
joblib.dump(metrics_all, os.path.join(MODEL_DIR, 'metrics.pkl'))
joblib.dump({
    'feature_cols': feature_cols,
    'cat_cols': cat_cols,
    'num_cols': num_cols,
    'target_cols': TARGET_COLS,
    'printer_types': sorted(df['Printer Type'].str.strip().str.lower().unique().tolist()),
    'materials': sorted(df['Material'].str.strip().unique().tolist()),
    'infill_patterns': sorted(set(pattern_map.values())),
}, os.path.join(MODEL_DIR, 'meta.pkl'))

print("\nAll models saved to:", MODEL_DIR)
print("Metrics summary:")
for t, m in metrics_all.items():
    print(f"  {t}: {m}")
