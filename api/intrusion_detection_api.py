"""
FastAPI REST API - Network Intrusion Detection System
Real-time detection with severity-based alerts
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from utils.intrusion_alert_generator import IntrusionAlertGenerator

# Initialize FastAPI
app = FastAPI(
    title="Network Intrusion Detection API",
    description="Real-time network intrusion detection with XGBoost and severity-based alerting",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and alert generator
model_data = None
alert_generator = None
feature_cols = None

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global model_data, alert_generator, feature_cols
    
    try:
        model_path = Path("models/unsw_xgboost_model.joblib")
        model_data = joblib.load(model_path)
        alert_generator = IntrusionAlertGenerator()
        feature_cols = model_data['feature_cols']
        print(f"✓ Model loaded successfully from {model_path}")
        print(f"✓ Features: {len(feature_cols)}")
        print(f"✓ Alert generator initialized")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        raise


# Pydantic models for API
class NetworkFlow(BaseModel):
    """Single network flow for analysis"""
    dur: float = Field(default=0.0, description="Flow duration")
    proto: float = Field(default=0.0, description="Protocol")
    service: float = Field(default=0.0, description="Service")
    state: float = Field(default=0.0, description="Connection state")
    spkts: float = Field(default=0.0, description="Source packets")
    dpkts: float = Field(default=0.0, description="Destination packets")
    sbytes: float = Field(default=0.0, description="Source bytes")
    dbytes: float = Field(default=0.0, description="Destination bytes")
    rate: float = Field(default=0.0, description="Packet rate")
    sttl: float = Field(default=0.0, description="Source TTL")
    dttl: float = Field(default=0.0, description="Destination TTL")
    sload: float = Field(default=0.0, description="Source load")
    dload: float = Field(default=0.0, description="Destination load")
    sloss: float = Field(default=0.0, description="Source packet loss")
    dloss: float = Field(default=0.0, description="Destination packet loss")
    sinpkt: float = Field(default=0.0, description="Source inter-packet time")
    dinpkt: float = Field(default=0.0, description="Destination inter-packet time")
    sjit: float = Field(default=0.0, description="Source jitter")
    djit: float = Field(default=0.0, description="Destination jitter")
    swin: float = Field(default=0.0, description="Source TCP window")
    stcpb: float = Field(default=0.0, description="Source TCP base seq")
    dtcpb: float = Field(default=0.0, description="Destination TCP base seq")
    dwin: float = Field(default=0.0, description="Destination TCP window")
    tcprtt: float = Field(default=0.0, description="TCP RTT")
    synack: float = Field(default=0.0, description="SYN-ACK time")
    ackdat: float = Field(default=0.0, description="ACK-data time")
    smean: float = Field(default=0.0, description="Source packet size mean")
    dmean: float = Field(default=0.0, description="Destination packet size mean")
    trans_depth: float = Field(default=0.0, description="Transaction depth")
    response_body_len: float = Field(default=0.0, description="Response body length")
    ct_srv_src: float = Field(default=0.0, description="Connection count srv src")
    ct_state_ttl: float = Field(default=0.0, description="Connection count state ttl")
    ct_dst_ltm: float = Field(default=0.0, description="Connection count dst ltm")
    ct_src_dport_ltm: float = Field(default=0.0, description="Connection count src dport ltm")
    ct_dst_sport_ltm: float = Field(default=0.0, description="Connection count dst sport ltm")
    ct_dst_src_ltm: float = Field(default=0.0, description="Connection count dst src ltm")
    is_ftp_login: float = Field(default=0.0, description="FTP login flag")
    ct_ftp_cmd: float = Field(default=0.0, description="FTP command count")
    ct_flw_http_mthd: float = Field(default=0.0, description="HTTP method count")
    ct_src_ltm: float = Field(default=0.0, description="Connection count src ltm")
    ct_srv_dst: float = Field(default=0.0, description="Connection count srv dst")
    is_sm_ips_ports: float = Field(default=0.0, description="Same IPs and ports flag")
    
    attack_type: Optional[str] = Field(default=None, description="Known attack type (optional)")


class BatchFlowRequest(BaseModel):
    """Batch network flows for analysis"""
    flows: List[NetworkFlow]
    min_severity: Optional[str] = Field(default="low", description="Minimum severity to include in response")


class AlertResponse(BaseModel):
    """Alert response"""
    is_alert: bool
    prediction: str
    attack_type: Optional[str]
    probability: float
    confidence: str
    severity: str
    risk_score: float
    recommended_action: str
    false_positive_likelihood: str
    message: str
    timestamp: str
    key_indicators: List[str]


class BatchAlertResponse(BaseModel):
    """Batch alert response"""
    total_flows: int
    alerts_generated: int
    critical_alerts: int
    high_alerts: int
    medium_alerts: int
    low_alerts: int
    info_alerts: int
    alerts: List[AlertResponse]


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Network Intrusion Detection API",
        "version": "1.0.0",
        "status": "operational",
        "model": "XGBoost",
        "endpoints": {
            "health": "/health",
            "analyze": "/api/v1/analyze",
            "batch": "/api/v1/analyze/batch",
            "stats": "/api/v1/stats",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "features": len(feature_cols),
        "accuracy": f"{model_data['metrics']['accuracy']*100:.2f}%",
        "f1_score": f"{model_data['metrics']['f1_score']:.4f}",
        "roc_auc": f"{model_data['metrics']['roc_auc']:.4f}"
    }


@app.post("/api/v1/analyze", response_model=AlertResponse)
async def analyze_flow(flow: NetworkFlow):
    """Analyze a single network flow"""
    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert to feature vector
        flow_dict = flow.dict(exclude={'attack_type'})
        feature_vector = [flow_dict.get(col, 0.0) for col in feature_cols]
        X = np.array([feature_vector])
        
        # Predict
        prediction = model_data['model'].predict(X)[0]
        probabilities = model_data['model'].predict_proba(X)[0]
        
        # Generate alert
        alert = alert_generator.generate_alert(
            prediction=prediction,
            probability=probabilities[1],  # Probability of attack
            features=flow_dict,
            attack_type=flow.attack_type
        )
        
        # Add timestamp
        alert['timestamp'] = datetime.now().isoformat()
        
        return alert
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/api/v1/analyze/batch", response_model=BatchAlertResponse)
async def analyze_batch(request: BatchFlowRequest):
    """Analyze multiple network flows"""
    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        flows = request.flows
        min_severity = request.min_severity
        
        # Convert to feature matrix
        feature_matrix = []
        features_list = []
        attack_types = []
        
        for flow in flows:
            flow_dict = flow.dict(exclude={'attack_type'})
            feature_vector = [flow_dict.get(col, 0.0) for col in feature_cols]
            feature_matrix.append(feature_vector)
            features_list.append(flow_dict)
            attack_types.append(flow.attack_type)
        
        X = np.array(feature_matrix)
        
        # Predict
        predictions = model_data['model'].predict(X)
        probabilities = model_data['model'].predict_proba(X)
        
        # Generate alerts
        alerts = alert_generator.batch_generate_alerts(
            predictions=predictions,
            probabilities=probabilities,
            features_list=features_list,
            attack_types=attack_types
        )
        
        # Add timestamps
        timestamp = datetime.now().isoformat()
        for alert in alerts:
            alert['timestamp'] = timestamp
        
        # Filter by severity
        filtered_alerts = alert_generator.filter_alerts_by_severity(alerts, min_severity)
        
        # Count by severity
        severity_counts = {
            'critical': sum(1 for a in filtered_alerts if a['severity'] == 'critical'),
            'high': sum(1 for a in filtered_alerts if a['severity'] == 'high'),
            'medium': sum(1 for a in filtered_alerts if a['severity'] == 'medium'),
            'low': sum(1 for a in filtered_alerts if a['severity'] == 'low'),
            'info': sum(1 for a in filtered_alerts if a['severity'] == 'info')
        }
        
        return {
            "total_flows": len(flows),
            "alerts_generated": len(filtered_alerts),
            "critical_alerts": severity_counts['critical'],
            "high_alerts": severity_counts['high'],
            "medium_alerts": severity_counts['medium'],
            "low_alerts": severity_counts['low'],
            "info_alerts": severity_counts['info'],
            "alerts": filtered_alerts
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")


@app.get("/api/v1/stats")
async def get_stats():
    """Get model statistics"""
    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    metrics = model_data['metrics']
    cm = model_data['confusion_matrix']
    
    return {
        "model_info": {
            "type": "XGBoost",
            "features": len(feature_cols),
            "classes": model_data['target_names'],
            "training_time": f"{metrics['training_time']:.2f}s"
        },
        "performance": {
            "accuracy": f"{metrics['accuracy']*100:.2f}%",
            "f1_score": metrics['f1_score'],
            "roc_auc": metrics['roc_auc'],
            "precision": metrics['precision'],
            "recall": metrics['recall'],
            "specificity": metrics['specificity']
        },
        "confusion_matrix": {
            "true_negatives": cm[0][0],
            "false_positives": cm[0][1],
            "false_negatives": cm[1][0],
            "true_positives": cm[1][1]
        },
        "detection_rates": {
            "attack_detection_rate": f"{metrics['recall']*100:.2f}%",
            "normal_detection_rate": f"{metrics['specificity']*100:.2f}%",
            "false_alarm_rate": f"{(1-metrics['specificity'])*100:.2f}%"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
