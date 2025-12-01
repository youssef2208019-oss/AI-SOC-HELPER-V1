"""
XGBoost Training - UNSW_NB15 Network Intrusion Detection
Binary classification: Normal (0) vs Attack (1)
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix, roc_auc_score
import joblib
from pathlib import Path
import time


def train_xgboost_unsw():
    """Train XGBoost on UNSW_NB15 dataset"""
    
    print("="*80)
    print(" XGBOOST TRAINING - UNSW_NB15 Network Intrusion Detection")
    print("="*80)
    
    # Load data
    print("\n[1/5] Loading UNSW_NB15 dataset...")
    train_df = pd.read_csv("data/UNSW_NB15_training_preprocessed.csv")
    test_df = pd.read_csv("data/UNSW_NB15_testing_preprocessed.csv")
    
    print(f"      Training: {len(train_df):,} samples")
    print(f"      Testing:  {len(test_df):,} samples")
    
    # Separate features and target
    print("\n[2/5] Preparing features...")
    
    # Remove non-feature columns
    feature_cols = [col for col in train_df.columns if col not in ['id', 'label', 'attack_cat']]
    
    X_train = train_df[feature_cols]
    y_train = train_df['label']
    
    X_test = test_df[feature_cols]
    y_test = test_df['label']
    
    print(f"      Features: {len(feature_cols)}")
    print(f"      Feature columns: {feature_cols[:10]}... (showing first 10)")
    
    # Check class distribution
    print(f"\n      Training class distribution:")
    print(f"      Normal (0):  {(y_train == 0).sum():,} ({(y_train == 0).mean()*100:.2f}%)")
    print(f"      Attack (1):  {(y_train == 1).sum():,} ({(y_train == 1).mean()*100:.2f}%)")
    
    # Train XGBoost with optimized parameters
    print("\n[3/5] Training XGBoost classifier...")
    print("      Parameters: max_depth=10, learning_rate=0.1, n_estimators=300")
    
    start_time = time.time()
    
    # Calculate scale_pos_weight for class imbalance
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        max_depth=10,
        learning_rate=0.1,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        tree_method='hist',
        eval_metric='logloss'
    )
    
    # Fit with evaluation set
    eval_set = [(X_train, y_train), (X_test, y_test)]
    model.fit(
        X_train, y_train,
        eval_set=eval_set,
        verbose=50
    )
    
    training_time = time.time() - start_time
    print(f"\n      Training completed in {training_time:.2f} seconds")
    
    # Predictions
    print("\n[4/5] Evaluating model...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='binary')
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\n" + "="*80)
    print(" RESULTS")
    print("="*80)
    print(f"\nAccuracy:  {accuracy*100:.2f}%")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack'], digits=4))
    
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                 Predicted")
    print(f"                Normal  Attack")
    print(f"Actual Normal   {cm[0,0]:>6,}  {cm[0,1]:>6,}")
    print(f"       Attack   {cm[1,0]:>6,}  {cm[1,1]:>6,}")
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\nDetailed Metrics:")
    print(f"  True Positives:  {tp:,}")
    print(f"  True Negatives:  {tn:,}")
    print(f"  False Positives: {fp:,}")
    print(f"  False Negatives: {fn:,}")
    print(f"  Precision:       {precision:.4f}")
    print(f"  Recall:          {recall:.4f}")
    print(f"  Specificity:     {specificity:.4f}")
    
    # Feature importance
    print(f"\n[5/5] Top 20 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(20)
    
    for idx, row in feature_importance.iterrows():
        print(f"   {row['feature']:25s} {row['importance']:.6f}")
    
    # Save model
    print(f"\nSaving model...")
    model_pkg = {
        'model': model,
        'feature_cols': feature_cols,
        'target_names': ['Normal', 'Attack'],
        'metrics': {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'precision': float(precision),
            'recall': float(recall),
            'specificity': float(specificity),
            'training_time': float(training_time)
        },
        'confusion_matrix': cm.tolist()
    }
    
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model_pkg, "models/unsw_xgboost_model.joblib")
    print(f"Saved to: models/unsw_xgboost_model.joblib")
    
    print("\n" + "="*80)
    if accuracy > 0.90:
        print(f"EXCELLENT! {accuracy*100:.2f}% accuracy achieved!")
    elif accuracy > 0.80:
        print(f"GOOD! {accuracy*100:.2f}% accuracy achieved!")
    elif accuracy > 0.70:
        print(f"MODERATE: {accuracy*100:.2f}% accuracy")
    else:
        print(f"NEEDS IMPROVEMENT: {accuracy*100:.2f}% accuracy")
    print("="*80)
    
    return model_pkg


if __name__ == "__main__":
    train_xgboost_unsw()
