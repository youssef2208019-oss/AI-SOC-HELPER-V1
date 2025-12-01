"""
Retrain XGBoost with Strong Regularization to Fix Overfitting
This will reduce false positives on normal traffic
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score
import joblib
from pathlib import Path
import time


def retrain_xgboost_regularized():
    """Retrain XGBoost with strong regularization to prevent overfitting"""
    
    print("="*80)
    print(" RETRAINING XGBOOST - With Regularization to Fix Overfitting")
    print("="*80)
    
    # Load data
    print("\n[1/6] Loading UNSW_NB15 dataset...")
    train_df = pd.read_csv("data/UNSW_NB15_training_preprocessed.csv")
    test_df = pd.read_csv("data/UNSW_NB15_testing_preprocessed.csv")
    
    print(f"      Training: {len(train_df):,} samples")
    print(f"      Testing:  {len(test_df):,} samples")
    
    # Separate features and target
    print("\n[2/6] Preparing features...")
    
    # Remove non-feature columns
    feature_cols = [col for col in train_df.columns if col not in ['id', 'label', 'attack_cat']]
    
    X_train = train_df[feature_cols]
    y_train = train_df['label']
    
    X_test = test_df[feature_cols]
    y_test = test_df['label']
    
    print(f"      Features: {len(feature_cols)}")
    
    # Check class distribution
    print(f"\n      Training class distribution:")
    print(f"      Normal (0):  {(y_train == 0).sum():,} ({(y_train == 0).mean()*100:.2f}%)")
    print(f"      Attack (1):  {(y_train == 1).sum():,} ({(y_train == 1).mean()*100:.2f}%)")
    
    # Calculate scale_pos_weight for balanced classes
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    
    # Train XGBoost with STRONG regularization to prevent overfitting
    print("\n[3/6] Training XGBoost with strong regularization...")
    print("      Parameters:")
    print("      - max_depth=4 (shallower trees, was 10)")
    print("      - learning_rate=0.03 (slower learning, was 0.1)")
    print("      - n_estimators=150 (fewer trees, was 300)")
    print("      - subsample=0.7 (70% data per tree)")
    print("      - colsample_bytree=0.7 (70% features per tree)")
    print("      - min_child_weight=10 (more samples per leaf, was 1)")
    print("      - gamma=0.3 (minimum loss reduction)")
    print("      - reg_alpha=1.0 (L1 regularization)")
    print("      - reg_lambda=2.0 (L2 regularization)")
    
    start_time = time.time()
    
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        max_depth=4,                    # Shallower trees (was 10)
        learning_rate=0.03,             # Slower learning (was 0.1)
        n_estimators=150,               # Fewer trees (was 300)
        subsample=0.7,                  # Use 70% of data per tree
        colsample_bytree=0.7,           # Use 70% of features per tree
        min_child_weight=10,            # Require more samples per leaf (was 1)
        gamma=0.3,                      # Minimum loss reduction for split
        reg_alpha=1.0,                  # L1 regularization (Lasso)
        reg_lambda=2.0,                 # L2 regularization (Ridge) - STRONGER
        scale_pos_weight=scale_pos,     # Balance classes
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    print(f"      Training completed in {training_time:.2f} seconds")
    
    # Cross-validation to check generalization
    print("\n[4/6] Cross-validation (5-fold) to check generalization...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1', n_jobs=-1)
    print(f"      CV F1 Scores: {cv_scores}")
    print(f"      Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    if cv_scores.std() > 0.05:
        print("      ⚠️  High variance - model may still be overfitting")
    else:
        print("      ✅ Low variance - good generalization!")
    
    # Predict on test set
    print("\n[5/6] Evaluating on test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate rates
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    print("\n" + "="*80)
    print(" TEST SET PERFORMANCE")
    print("="*80)
    print(f"\n  Accuracy:     {accuracy*100:.2f}%")
    print(f"  Precision:    {precision*100:.2f}%")
    print(f"  Recall:       {recall*100:.2f}%")
    print(f"  F1 Score:     {f1:.4f}")
    print(f"  ROC AUC:      {roc_auc:.4f}")
    print(f"  Specificity:  {specificity*100:.2f}%")
    
    print("\n  Confusion Matrix:")
    print(f"    True Negatives (Normal correctly identified):  {tn:,}")
    print(f"    False Positives (Normal flagged as Attack):    {fp:,}")
    print(f"    False Negatives (Attack missed):               {fn:,}")
    print(f"    True Positives (Attack correctly detected):    {tp:,}")
    
    print(f"\n  Detection Rates:")
    print(f"    Attack Detection Rate:  {recall*100:.2f}%")
    print(f"    Normal Detection Rate:  {specificity*100:.2f}%")
    print(f"    False Alarm Rate:       {false_alarm_rate*100:.2f}%")
    
    # Compare with old model
    print("\n" + "="*80)
    print(" COMPARISON WITH OLD MODEL")
    print("="*80)
    
    try:
        old_model_data = joblib.load("unsw_xgboost_model.joblib")
        old_acc = old_model_data['metrics']['accuracy']
        old_far = 1 - old_model_data['metrics']['specificity']
        
        print(f"\n  Old Model:")
        print(f"    Accuracy:         {old_acc*100:.2f}%")
        print(f"    False Alarm Rate: {old_far*100:.2f}%")
        
        print(f"\n  New Model:")
        print(f"    Accuracy:         {accuracy*100:.2f}%")
        print(f"    False Alarm Rate: {false_alarm_rate*100:.2f}%")
        
        print(f"\n  Improvement:")
        print(f"    Accuracy Change:         {(accuracy - old_acc)*100:+.2f}%")
        print(f"    False Alarm Reduction:   {(old_far - false_alarm_rate)*100:+.2f}%")
        
        if false_alarm_rate < old_far:
            print("    ✅ BETTER: Reduced false positives!")
        else:
            print("    ⚠️  False alarm rate increased")
            
    except Exception as e:
        print(f"    (Could not load old model for comparison: {e})")
    
    # Test on specific normal patterns
    print("\n" + "="*80)
    print(" TESTING ON NORMAL WEB BROWSING PATTERN")
    print("="*80)
    
    # Create a realistic normal web browsing flow
    normal_web_data = {col: 0.0 for col in feature_cols}
    normal_web_data.update({
        'dur': 1.0,
        'proto': 6,  # TCP
        'state': 0,  # CON
        'sttl': 64,
        'dttl': 64,
        'rate': 45,
        'sbytes': 150,
        'dbytes': 120,
        'spkts': 10,
        'dpkts': 8,
        'swin': 255,
        'dwin': 255,
        'ct_state_ttl': 2
    })
    
    normal_web = pd.DataFrame([normal_web_data])
    
    pred = model.predict(normal_web)[0]
    proba = model.predict_proba(normal_web)[0]
    
    print(f"\n  Input: Normal web browsing (TTL=64, rate=45, balanced traffic)")
    print(f"  ML Prediction: {'Attack' if pred == 1 else 'Normal'}")
    print(f"  Normal Probability: {proba[0]*100:.2f}%")
    print(f"  Attack Probability: {proba[1]*100:.2f}%")
    
    if pred == 1 or proba[1] > 0.5:
        print("  ⚠️  WARNING: Still classifying normal traffic as attack!")
        print("      ABAC rules in GUI will override this.")
    else:
        print("  ✅ EXCELLENT: Correctly identified as normal traffic!")
    
    # Save model with metadata
    print("\n[6/6] Saving regularized model...")
    
    model_package = {
        'model': model,
        'feature_cols': feature_cols,
        'target_names': ['Normal', 'Attack'],
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'specificity': specificity,
            'false_alarm_rate': false_alarm_rate
        },
        'confusion_matrix': cm.tolist(),
        'training_time': training_time,
        'cv_scores': cv_scores.tolist(),
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'regularization': {
            'max_depth': 4,
            'learning_rate': 0.03,
            'min_child_weight': 10,
            'gamma': 0.3,
            'reg_alpha': 1.0,
            'reg_lambda': 2.0
        }
    }
    
    # Backup old model
    old_model_path = Path("unsw_xgboost_model.joblib")
    if old_model_path.exists():
        backup_path = Path("unsw_xgboost_model_backup.joblib")
        print(f"      Backing up old model to: {backup_path}")
        import shutil
        shutil.copy(old_model_path, backup_path)
    
    # Save new model
    joblib.dump(model_package, old_model_path)
    print(f"      ✅ Regularized model saved to: {old_model_path}")
    
    print("\n" + "="*80)
    print(" RETRAINING COMPLETE!")
    print("="*80)
    print("\nNext steps:")
    print("  1. Restart Streamlit GUI: streamlit run app_gui.py")
    print("  2. Test with 'Normal Web Browsing' sample")
    print("  3. Should now show as Normal (not Attack)")
    print("="*80)


if __name__ == "__main__":
    retrain_xgboost_regularized()
