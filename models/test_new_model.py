"""Quick test of the newly trained model on normal traffic"""

import joblib
import numpy as np
import pandas as pd

print("="*80)
print(" TESTING NEW MODEL ON NORMAL TRAFFIC")
print("="*80)

# Load model
print("\n[1/3] Loading new model...")
model_pkg = joblib.load("models/unsw_xgboost_model.joblib")
model = model_pkg['model']
feature_cols = model_pkg['feature_cols']

print(f"      Model loaded successfully")
print(f"      False Alarm Rate: {model_pkg['metrics']['false_alarm_rate']*100:.2f}%")

# Test Case 1: Normal web browsing
print("\n[2/3] Test Case 1: Normal Web Browsing")
print("      TTL=64, rate=45, spkts=12, dpkts=10")

normal_web = {col: 0.0 for col in feature_cols}
normal_web.update({
    'dur': 1.5, 'proto': 6, 'state': 0,
    'sttl': 64, 'dttl': 64, 'rate': 45,
    'sbytes': 180, 'dbytes': 150,
    'spkts': 12, 'dpkts': 10,
    'swin': 255, 'dwin': 255,
    'ct_state_ttl': 2,
    'smean': 15, 'dmean': 15,
    'sload': 960, 'dload': 800
})

df = pd.DataFrame([normal_web])
pred = model.predict(df)[0]
proba = model.predict_proba(df)[0]

print(f"\n      Prediction: {'Attack ❌' if pred == 1 else 'Normal ✅'}")
print(f"      Confidence: Normal {proba[0]*100:.2f}% | Attack {proba[1]*100:.2f}%")

if pred == 0:
    print("      ✅ SUCCESS: Model correctly identifies normal traffic!")
else:
    print("      ❌ FAILED: Still predicting attack on normal traffic")

# Test Case 2: DoS attack
print("\n[3/3] Test Case 2: DoS Flood Attack")
print("      TTL=28, rate=8500, spkts=850, dpkts=12")

attack_dos = {col: 0.0 for col in feature_cols}
attack_dos.update({
    'dur': 0.1, 'proto': 6, 'state': 4,
    'sttl': 28, 'dttl': 64, 'rate': 8500,
    'sbytes': 42500, 'dbytes': 600,
    'spkts': 850, 'dpkts': 12,
    'swin': 0, 'dwin': 255,
    'ct_state_ttl': 1,
    'smean': 50, 'dmean': 50,
    'sload': 425000, 'dload': 6000
})

df2 = pd.DataFrame([attack_dos])
pred2 = model.predict(df2)[0]
proba2 = model.predict_proba(df2)[0]

print(f"\n      Prediction: {'Attack ✅' if pred2 == 1 else 'Normal ❌'}")
print(f"      Confidence: Normal {proba2[0]*100:.2f}% | Attack {proba2[1]*100:.2f}%")

if pred2 == 1:
    print("      ✅ SUCCESS: Model correctly identifies attack!")
else:
    print("      ❌ FAILED: Missed the attack")

print("\n" + "="*80)
print(" TEST COMPLETE")
print("="*80)

if pred == 0 and pred2 == 1:
    print("\n✅ EXCELLENT: Model works correctly on both normal and attack traffic!")
    print("   You can now restart Streamlit and test with CSV files.")
elif pred == 0:
    print("\n⚠️  PARTIAL: Model identifies normal traffic but may miss attacks")
elif pred2 == 1:
    print("\n⚠️  PARTIAL: Model catches attacks but still false positives on normal")
else:
    print("\n❌ FAILED: Model needs more work")

print("="*80)
