"""
FastAPI Application for AI SOC Helper
RESTful API for log ingestion and real-time threat analysis
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from preprocessing.feature_extractor import LogFeatureExtractor
from utils.alert_generator import AlertGenerator

# Initialize FastAPI app
app = FastAPI(
    title="AI SOC Helper API",
    description="Intelligent log analysis with AI-powered severity prediction and false positive reduction",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model
model_data = None
alert_generator = None

# Pydantic models for API
class LogEntry(BaseModel):
    """Single log entry for analysis"""
    event_id: Optional[str] = None
    timestamp: str
    event_type: str
    source: str
    severity: Optional[str] = None
    raw_log: Optional[str] = None
    user: Optional[str] = None
    action: Optional[str] = None
    object: Optional[str] = None
    src_ip: Optional[str] = None
    dst_ip: Optional[str] = None
    src_port: Optional[float] = None
    dst_port: Optional[float] = None
    protocol: Optional[str] = None
    bytes: Optional[float] = None
    duration: Optional[float] = None
    alert_type: Optional[str] = None
    signature_id: Optional[str] = None
    category: Optional[str] = None
    device_type: Optional[str] = None
    device_id: Optional[str] = None
    firmware_version: Optional[str] = None
    cloud_service: Optional[str] = None
    resource_id: Optional[str] = None
    model_id: Optional[str] = None
    input_hash: Optional[str] = None
    output_hash: Optional[str] = None
    mac_address: Optional[str] = None
    method: Optional[str] = None
    advanced_metadata: Optional[str] = None
    behavioral_analytics: Optional[str] = None
    process_id: Optional[float] = None
    parent_process: Optional[str] = None
    additional_info: Optional[str] = None
    description: Optional[str] = None
    
    # Missing indicators
    user_missing: int = 0
    parent_process_missing: int = 0
    process_id_missing: int = 0
    mac_address_missing: int = 0
    firmware_version_missing: int = 0

    class Config:
        json_schema_extra = {
            "example": {
                "event_id": "evt-12345",
                "timestamp": "2025-11-30T10:30:00",
                "event_type": "firewall",
                "source": "Palo Alto Firewall",
                "user": "admin",
                "action": "deny",
                "src_ip": "192.168.1.100",
                "dst_ip": "10.0.0.50",
                "dst_port": 443,
                "protocol": "TCP",
                "behavioral_analytics": "{'baseline_deviation': 2.5, 'entropy': 4.2, 'rare_event': True}"
            }
        }

class BatchLogRequest(BaseModel):
    """Batch of log entries for analysis"""
    logs: List[LogEntry]
    filter_low_confidence: bool = Field(
        default=True,
        description="Filter alerts with low confidence to reduce false positives"
    )

class AlertResponse(BaseModel):
    """Response containing generated alert"""
    alert_id: str
    timestamp: str
    severity: str
    severity_score: int
    confidence: float
    log_summary: Dict
    prediction_details: Dict
    recommended_action: str
    false_positive_likelihood: str
    network_details: Optional[Dict] = None
    attack_type: Optional[str] = None

class AnalysisResponse(BaseModel):
    """Response for batch log analysis"""
    total_logs_analyzed: int
    total_alerts_generated: int
    alerts: List[AlertResponse]
    summary: Dict
    processing_time_ms: float

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_path: str
    features_count: int
    timestamp: str


def load_model():
    """Load the trained model and feature extractor"""
    global model_data, alert_generator
    
    model_path = Path("models/soc_xgboost_model.joblib")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    print(f"Loading model from: {model_path}")
    model_data = joblib.load(model_path)
    
    # Initialize alert generator with tuned thresholds
    alert_generator = AlertGenerator(confidence_thresholds={
        'info': 0.40,
        'low': 0.45,
        'medium': 0.50,
        'high': 0.60,
        'critical': 0.70,
        'emergency': 0.80
    })
    
    print("Model loaded successfully!")
    return model_data


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        load_model()
        print("API is ready to receive logs!")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        print("API will start but prediction endpoints will not work")


@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "AI SOC Helper API",
        "version": "1.0.0",
        "description": "Intelligent log analysis with AI-powered severity prediction",
        "endpoints": {
            "health": "/health",
            "analyze_single": "/api/v1/analyze",
            "analyze_batch": "/api/v1/analyze/batch",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    model_loaded = model_data is not None
    
    return {
        "status": "healthy" if model_loaded else "model_not_loaded",
        "model_loaded": model_loaded,
        "model_path": "models/soc_xgboost_model.joblib",
        "features_count": 37 if model_loaded else 0,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/v1/analyze", response_model=AlertResponse, tags=["Analysis"])
async def analyze_single_log(log: LogEntry):
    """
    Analyze a single log entry and generate alert if needed
    """
    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")
    
    try:
        start_time = datetime.now()
        
        # Convert log to DataFrame
        log_dict = log.dict()
        df = pd.DataFrame([log_dict])
        
        # Add missing columns with None values
        required_columns = ['signature_id', 'category', 'additional_info', 'description',
                          'device_id', 'firmware_version', 'resource_id', 'model_id',
                          'input_hash', 'output_hash', 'mac_address', 'method', 'raw_log']
        for col in required_columns:
            if col not in df.columns:
                df[col] = None
        
        # Extract features
        feature_extractor = model_data['feature_extractor']
        X = feature_extractor.transform(df)
        
        # Generate alert
        alerts = alert_generator.batch_generate_alerts(
            model=model_data['model'],
            log_data_list=[log_dict],
            features=X.values,
            filter_by_confidence=True
        )
        
        if not alerts:
            # No alert generated (filtered by confidence)
            raise HTTPException(
                status_code=200,
                detail="Log analyzed but no alert generated (low confidence threshold not met)"
            )
        
        return alerts[0]
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")


@app.post("/api/v1/analyze/batch", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_batch_logs(request: BatchLogRequest):
    """
    Analyze a batch of log entries and generate alerts
    """
    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")
    
    try:
        start_time = datetime.now()
        
        # Convert logs to DataFrame
        logs_dict = [log.dict() for log in request.logs]
        df = pd.DataFrame(logs_dict)
        
        # Add missing columns with None values
        required_columns = ['signature_id', 'category', 'additional_info', 'description',
                          'device_id', 'firmware_version', 'resource_id', 'model_id',
                          'input_hash', 'output_hash', 'mac_address', 'method', 'raw_log']
        for col in required_columns:
            if col not in df.columns:
                df[col] = None
        
        # Extract features
        feature_extractor = model_data['feature_extractor']
        X = feature_extractor.transform(df)
        
        # Generate alerts
        alerts = alert_generator.batch_generate_alerts(
            model=model_data['model'],
            log_data_list=logs_dict,
            features=X.values,
            filter_by_confidence=request.filter_low_confidence
        )
        
        # Get summary statistics
        summary = alert_generator.get_summary_statistics(alerts)
        
        # Calculate processing time
        end_time = datetime.now()
        processing_time_ms = (end_time - start_time).total_seconds() * 1000
        
        return {
            "total_logs_analyzed": len(request.logs),
            "total_alerts_generated": len(alerts),
            "alerts": alerts,
            "summary": summary,
            "processing_time_ms": round(processing_time_ms, 2)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch analysis error: {str(e)}")


@app.get("/api/v1/stats", tags=["Statistics"])
async def get_model_stats():
    """Get model training statistics and performance metrics"""
    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    metrics = model_data.get('metrics', {})
    
    return {
        "model_info": {
            "type": "XGBoost Classifier",
            "features": 37,
            "classes": 6,
            "severity_levels": model_data.get('severity_names', [])
        },
        "training_metrics": {
            "accuracy": metrics.get('accuracy', 0),
            "precision": metrics.get('precision', 0),
            "recall": metrics.get('recall', 0),
            "f1_score": metrics.get('f1_score', 0),
            "trained_on": metrics.get('timestamp', 'unknown')
        },
        "confidence_thresholds": alert_generator.confidence_thresholds if alert_generator else {}
    }


# Run with: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
