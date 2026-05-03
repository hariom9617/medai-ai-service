from pydantic import BaseModel
from datetime import datetime
from typing import List, Dict, Any


class HealthResponse(BaseModel):
    status: str
    model: str
    timestamp: datetime


class FeaturesResponse(BaseModel):
    patientId: str
    totalLogs7d: int
    totalLogs30d: int
    missRate7d: float
    missRate30d: float
    delayMean: float
    streakCurrent: int
    streakBrokenCount: int
    timeOfDayRisk: float
    dayOfWeekRisk: float
    adherence7d: float
    adherence30d: float


class PredictionResponse(BaseModel):
    patientId: str
    riskScore: float
    riskLevel: str
    topFactors: List[str]
    insightText: str
    features: Dict[str, Any]
    modelType: str


class BatchPredictionResponse(BaseModel):
    predictions: List[Dict[str, Any]]
    total: int
    highRiskCount: int
    processedAt: datetime
