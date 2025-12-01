"""Test the CSV file directly"""
import pandas as pd
import joblib
import numpy as np

# Load model
model_pkg = joblib.load("models/unsw_xgboost_model.joblib")
model = model_pkg['model']
feature_cols = model_pkg['feature_cols']

# Load CSV
df = pd.read_csv("test_data/mixed_traffic_labeled.csv")

print("="*80)
print(" TESTING FIRST 10 ROWS FROM mixed_traffic_labeled.csv")
print("="*80)

for idx in range(min(10, len(df))):
    row = df.iloc[idx]
    
    # Service mapping
    service_map = {'http': 0, 'https': 1, 'ftp': 2, 'smtp': 3, 'dns': 4, 'ssh': 5, 'telnet': 6, 'pop3': 7, 'imap': 8, '-': 0}
    service_val = service_map.get(str(row['service']).lower(), 0)
    
    # Build feature dict using ALL CSV columns directly
    features = {col: 0.0 for col in feature_cols}
    for col in feature_cols:
        if col in df.columns:
            val = row[col]
            if col == 'service':
                features[col] = float(service_val)
            elif col == 'state':
                # State mapping: CON=0, RST=4
                if str(val).upper() == 'CON':
                    features[col] = 0.0
                elif str(val).upper() == 'RST':
                    features[col] = 4.0
                else:
                    features[col] = float(val)
            else:
                try:
                    features[col] = float(val)
                except:
                    features[col] = 0.0
    
    # Create feature vector
    X = np.array([features[col] for col in feature_cols], dtype=np.float32).reshape(1, -1)
    
    # Predict
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    
    actual = row['attack_type']
    pred_label = "Attack" if pred == 1 else "Normal"
    
    match = "✅" if (pred == 1 and actual != "Normal") or (pred == 0 and actual == "Normal") else "❌"
    
    print(f"\nRow {idx+1}: {actual}")
    print(f"  TTL={row['sttl']}, rate={row['rate']}, spkts={row['spkts']}, state={row['state']}")
    print(f"  Model: {pred_label} ({proba[1]*100:.1f}% attack)")
    print(f"  Result: {match}")

print("\n" + "="*80)
