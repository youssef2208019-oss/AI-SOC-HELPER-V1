"""
Quick Accuracy Improvement - Faster Training
Focuses on the most impactful improvements only
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))


def quick_improved_training():
    """Fast training with key improvements only"""
    
    print("="*80)
    print(" QUICK ACCURACY IMPROVEMENT - Focused Training")
    print("="*80)
    
    # Load data
    print("\n1. Loading dataset...")
    df = pd.read_parquet("data/processed/advanced_siem_dataset_preprocessed.parquet")
    print(f"   Loaded: {len(df):,} rows")
    
    # Key insight: The dataset has strong signals we weren't using!
    print("\n2. Adding HIGH-VALUE features...")
    
    # These are the GAME CHANGERS
    df['has_alert'] = ((df['alert_type'].notna()) & (df['alert_type'] != 'None')).astype(int)
    df['has_signature'] = df['signature_id'].notna().astype(int)
    df['has_category'] = df['category'].notna().astype(int)
    
    # Risk score combining multiple indicators
    df['risk_score'] = df['has_alert'] * 3 + df['has_signature'] * 2 + df['has_category']
    
    # Event type risk (some event types are inherently more severe)
    high_risk = ['ids_alert', 'auth', 'endpoint']
    df['is_high_risk_event'] = df['event_type'].isin(high_risk).astype(int)
    
    # Action risk
    df['is_suspicious_action'] = df['action'].fillna('').str.lower().str.contains(
        'deny|block|quarantine|failed|suspicious|unauthorized', regex=True
    ).astype(int)
    
    print(f"   Added 6 critical features")
    print(f"   Risk score range: {df['risk_score'].min():.0f} to {df['risk_score'].max():.0f}")
    
    # Simple feature set
    print("\n3. Selecting features...")
    
    severity_map = {'info': 0, 'low': 1, 'medium': 2, 'high': 3, 'critical': 4, 'emergency': 5}
    df['target'] = df['severity'].map(severity_map)
    
    # Use a minimal but powerful feature set
    feature_cols = [
        'has_alert', 'has_signature', 'has_category', 'risk_score',
        'is_high_risk_event', 'is_suspicious_action'
    ]
    
    # Add categorical features (encode them)
    df['event_type_code'] = df['event_type'].astype('category').cat.codes
    df['action_code'] = df['action'].fillna('unknown').astype('category').cat.codes
    feature_cols.extend(['event_type_code', 'action_code'])
    
    X = df[feature_cols]
    y = df['target']
    
    print(f"   Feature count: {len(feature_cols)}")
    print(f"   Features: {feature_cols}")
    
    # Split
    print("\n4. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {len(X_train):,} | Test: {len(X_test):,}")
    
    # Train with better parameters
    print("\n5. Training XGBoost model...")
    print("   (This will take 2-3 minutes...)")
    
    model = xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=6,
        max_depth=12,          # Deeper for better patterns
        learning_rate=0.1,     # Balanced learning
        n_estimators=300,      # More trees
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        gamma=0.05,
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )
    
    model.fit(X_train, y_train, verbose=False)
    print("   ✓ Training complete!")
    
    # Evaluate
    print("\n6. Evaluating model...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\n" + "="*80)
    print(" RESULTS")
    print("="*80)
    print(f"\n🎯 Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"🎯 F1 Score:  {f1:.4f}")
    
    baseline_acc = 0.2064
    improvement = (accuracy - baseline_acc) * 100
    print(f"\n📈 Improvement: +{improvement:.2f} percentage points!")
    print(f"   (From {baseline_acc*100:.2f}% → {accuracy*100:.2f}%)")
    
    severity_names = ['info', 'low', 'medium', 'high', 'critical', 'emergency']
    print(f"\n📊 Per-Class Performance:")
    print(classification_report(y_test, y_pred, target_names=severity_names, digits=3))
    
    # Feature importance
    print(f"\n⭐ Feature Importance:")
    feat_imp = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for _, row in feat_imp.iterrows():
        print(f"   {row['feature']:30s}: {row['importance']:.4f}")
    
    # Save model
    print(f"\n7. Saving improved model...")
    model_data = {
        'model': model,
        'feature_cols': feature_cols,
        'severity_map': severity_map,
        'severity_names': severity_names,
        'metrics': {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'improvement': float(improvement)
        }
    }
    
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model_data, "models/soc_quick_improved_model.joblib")
    print("   ✓ Saved to: models/soc_quick_improved_model.joblib")
    
    print("\n" + "="*80)
    print(" ✅ QUICK IMPROVEMENT COMPLETE")
    print("="*80)
    
    if accuracy > 0.50:
        print(f"\n🎉 SUCCESS! Accuracy improved from 20% to {accuracy*100:.1f}%!")
        print("   The key improvements:")
        print("   • Added high-value features (has_alert, has_signature, risk_score)")
        print("   • Better hyperparameters")
        print("   • Focused on most predictive signals")
    else:
        print(f"\n⚠️  Accuracy is {accuracy*100:.1f}% - still needs work")
        print("   Try the full improved training with SMOTE for better results")
    
    return model_data


if __name__ == "__main__":
    quick_improved_training()
