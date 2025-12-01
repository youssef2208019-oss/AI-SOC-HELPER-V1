"""Check if labels are inverted"""
import joblib
import pandas as pd
import numpy as np

print("="*80)
print(" CHECKING LABEL INVERSION")
print("="*80)

# Load model
model_pkg = joblib.load("models/unsw_xgboost_model.joblib")
model = model_pkg['model']
feature_cols = model_pkg['feature_cols']
print("\nTarget names from model:", model_pkg.get('target_names'))

# Test 1: Obviously normal traffic (should predict 0)
print("\n[Test 1] Normal HTTPS browsing")
print("  TTL=64, rate=45, spkts=12, dpkts=10, state=CON")
normal = {col: 0.0 for col in feature_cols}
normal.update({
    'dur': 1.5, 'proto': 6, 'state': 0, 'service': 1,
    'sttl': 64, 'dttl': 64, 'rate': 45,
    'sbytes': 180, 'dbytes': 150, 'spkts': 12, 'dpkts': 10,
    'swin': 255, 'dwin': 255, 'smean': 15, 'dmean': 15,
    'sload': 1125, 'dload': 975, 'ct_state_ttl': 2
})
df1 = pd.DataFrame([normal])
pred1 = model.predict(df1)[0]
proba1 = model.predict_proba(df1)[0]
print(f"  Model prediction: {pred1}")
print(f"  Probabilities: Class 0={proba1[0]*100:.1f}% | Class 1={proba1[1]*100:.1f}%")

# Test 2: Obviously attack traffic (DoS)
print("\n[Test 2] DoS Flood Attack")
print("  TTL=28, rate=8500, spkts=850, dpkts=12, state=RST")
attack = {col: 0.0 for col in feature_cols}
attack.update({
    'dur': 0.1, 'proto': 6, 'state': 4, 'service': 0,
    'sttl': 28, 'dttl': 64, 'rate': 8500,
    'sbytes': 42500, 'dbytes': 600, 'spkts': 850, 'dpkts': 12,
    'swin': 0, 'dwin': 255, 'smean': 50, 'dmean': 50,
    'sload': 425000, 'dload': 6000, 'ct_state_ttl': 1
})
df2 = pd.DataFrame([attack])
pred2 = model.predict(df2)[0]
proba2 = model.predict_proba(df2)[0]
print(f"  Model prediction: {pred2}")
print(f"  Probabilities: Class 0={proba2[0]*100:.1f}% | Class 1={proba2[1]*100:.1f}%")

print("\n" + "="*80)
print(" DIAGNOSIS")
print("="*80)

if pred1 == 1 and pred2 == 0:
    print("\n❌ LABELS ARE INVERTED!")
    print("   Model predicts 1 for normal, 0 for attacks")
    print("   Should be: 0=Normal, 1=Attack")
    print("\n   FIX: Need to flip predictions or retrain with correct labels")
elif pred1 == 0 and pred2 == 1:
    print("\n✅ Labels are correct")
    print("   0=Normal, 1=Attack")
else:
    print("\n⚠️  Model is confused on both")
    print(f"   Normal predicted as: {pred1}")
    print(f"   Attack predicted as: {pred2}")

print("="*80)
