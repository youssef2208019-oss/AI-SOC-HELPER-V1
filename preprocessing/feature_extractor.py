"""
Feature Engineering Pipeline for AI SOC Helper
Extracts and transforms raw log features into ML-ready format
"""

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler
import json
import re
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class LogFeatureExtractor:
    """Extract features from raw SIEM logs for ML model"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.severity_mapping = {
            'info': 0,
            'low': 1,
            'medium': 2,
            'high': 3,
            'critical': 4,
            'emergency': 5
        }
        
    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based features"""
        print("Extracting temporal features...")
        
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        
        return df
    
    def parse_behavioral_analytics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse behavioral analytics JSON field"""
        print("Parsing behavioral analytics...")
        
        def extract_ba_features(ba_string):
            """Extract features from behavioral analytics"""
            features = {
                'baseline_deviation': np.nan,
                'entropy': np.nan,
                'rare_event': 0
            }
            
            if pd.isna(ba_string) or ba_string == 'None':
                return features
                
            try:
                if isinstance(ba_string, str):
                    ba_dict = eval(ba_string)
                else:
                    ba_dict = ba_string
                    
                features['baseline_deviation'] = ba_dict.get('baseline_deviation', np.nan)
                features['entropy'] = ba_dict.get('entropy', np.nan)
                features['rare_event'] = 1 if ba_dict.get('rare_event', False) else 0
            except:
                pass
                
            return features
        
        ba_features = df['behavioral_analytics'].apply(extract_ba_features).apply(pd.Series)
        df = pd.concat([df, ba_features], axis=1)
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical variables"""
        print("Encoding categorical features...")
        
        categorical_cols = ['event_type', 'source', 'action', 'protocol', 
                           'device_type', 'cloud_service']
        
        for col in categorical_cols:
            if col in df.columns:
                # Fill missing values
                df[col] = df[col].fillna('UNKNOWN')
                
                if fit:
                    le = LabelEncoder()
                    df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    if col in self.label_encoders:
                        le = self.label_encoders[col]
                        # Handle unseen categories
                        df[f'{col}_encoded'] = df[col].apply(
                            lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else -1
                        )
        
        return df
    
    def extract_network_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract network-related features"""
        print("Extracting network features...")
        
        # IP address features
        df['has_src_ip'] = df['src_ip'].notna().astype(int)
        df['has_dst_ip'] = df['dst_ip'].notna().astype(int)
        
        # Port features
        df['src_port_filled'] = df['src_port'].fillna(0)
        df['dst_port_filled'] = df['dst_port'].fillna(0)
        df['has_src_port'] = df['src_port'].notna().astype(int)
        df['has_dst_port'] = df['dst_port'].notna().astype(int)
        
        # Well-known port flags
        df['dst_port_wellknown'] = df['dst_port_filled'].apply(
            lambda x: 1 if x in [21, 22, 23, 25, 53, 80, 110, 143, 443, 3389] else 0
        )
        
        # Bytes and duration
        df['bytes_filled'] = df['bytes'].fillna(0)
        df['duration_filled'] = df['duration'].fillna(0)
        df['has_bytes'] = df['bytes'].notna().astype(int)
        df['has_duration'] = df['duration'].notna().astype(int)
        
        # Bytes per second (avoid division by zero)
        df['bytes_per_sec'] = df.apply(
            lambda row: row['bytes_filled'] / row['duration_filled'] 
            if row['duration_filled'] > 0 else 0, axis=1
        )
        
        return df
    
    def extract_alert_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract alert-related features"""
        print("Extracting alert features...")
        
        # Alert type presence
        df['has_alert_type'] = ((df['alert_type'].notna()) & 
                                (df['alert_type'] != 'None')).astype(int)
        
        # Signature ID presence
        df['has_signature'] = df['signature_id'].notna().astype(int)
        
        return df
    
    def create_frequency_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Create frequency-based features"""
        print("Creating frequency features...")
        
        if fit:
            # User frequency
            self.user_freq = df['user'].value_counts().to_dict()
            # Event type frequency
            self.event_type_freq = df['event_type'].value_counts().to_dict()
            # Source frequency
            self.source_freq = df['source'].value_counts().to_dict()
        
        df['user_frequency'] = df['user'].map(self.user_freq).fillna(0)
        df['event_type_frequency'] = df['event_type'].map(self.event_type_freq).fillna(0)
        df['source_frequency'] = df['source'].map(self.source_freq).fillna(0)
        
        return df
    
    def select_model_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select final features for model training"""
        print("Selecting model features...")
        
        feature_columns = [
            # Temporal
            'hour', 'day_of_week', 'is_weekend', 'is_business_hours', 
            'day_of_month', 'month',
            
            # Categorical encoded
            'event_type_encoded', 'source_encoded', 'action_encoded', 
            'protocol_encoded', 'device_type_encoded', 'cloud_service_encoded',
            
            # Behavioral
            'baseline_deviation', 'entropy', 'rare_event',
            
            # Network
            'has_src_ip', 'has_dst_ip', 'src_port_filled', 'dst_port_filled',
            'has_src_port', 'has_dst_port', 'dst_port_wellknown',
            'bytes_filled', 'duration_filled', 'has_bytes', 'has_duration',
            'bytes_per_sec',
            
            # Alert
            'has_alert_type', 'has_signature',
            
            # Frequency
            'user_frequency', 'event_type_frequency', 'source_frequency',
            
            # Missing indicators
            'user_missing', 'parent_process_missing', 'process_id_missing',
            'mac_address_missing', 'firmware_version_missing'
        ]
        
        # Filter only existing columns
        existing_features = [col for col in feature_columns if col in df.columns]
        
        return df[existing_features]
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit and transform training data
        Returns: (X_features, y_target)
        """
        print("="*80)
        print("FEATURE ENGINEERING PIPELINE - FIT & TRANSFORM")
        print("="*80)
        
        # Make a copy to avoid modifying original
        df_processed = df.copy()
        
        # Extract all features
        df_processed = self.extract_temporal_features(df_processed)
        df_processed = self.parse_behavioral_analytics(df_processed)
        df_processed = self.encode_categorical_features(df_processed, fit=True)
        df_processed = self.extract_network_features(df_processed)
        df_processed = self.extract_alert_features(df_processed)
        df_processed = self.create_frequency_features(df_processed, fit=True)
        
        # Get features
        X = self.select_model_features(df_processed)
        
        # Fill any remaining NaN values
        X = X.fillna(0)
        
        # Encode target variable
        y = df_processed['severity'].map(self.severity_mapping)
        
        print(f"\nFinal feature matrix shape: {X.shape}")
        print(f"Target variable shape: {y.shape}")
        print(f"Features: {list(X.columns)}")
        print("="*80)
        
        return X, y
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted encoders
        """
        print("Transforming new data...")
        
        df_processed = df.copy()
        
        # Extract all features (fit=False to use existing encoders)
        df_processed = self.extract_temporal_features(df_processed)
        df_processed = self.parse_behavioral_analytics(df_processed)
        df_processed = self.encode_categorical_features(df_processed, fit=False)
        df_processed = self.extract_network_features(df_processed)
        df_processed = self.extract_alert_features(df_processed)
        df_processed = self.create_frequency_features(df_processed, fit=False)
        
        # Get features
        X = self.select_model_features(df_processed)
        
        # Fill any remaining NaN values
        X = X.fillna(0)
        
        return X


# Example usage
if __name__ == "__main__":
    print("Testing Feature Extractor...")
    
    # Load data
    df = pd.read_parquet("../data/processed/advanced_siem_dataset_preprocessed.parquet")
    print(f"Loaded {len(df):,} records")
    
    # Initialize extractor
    extractor = LogFeatureExtractor()
    
    # Fit and transform
    X, y = extractor.fit_transform(df.head(1000))  # Test on 1000 records
    
    print(f"\nSample features:\n{X.head()}")
    print(f"\nSample target:\n{y.head()}")
    print(f"\nFeature statistics:\n{X.describe()}")
