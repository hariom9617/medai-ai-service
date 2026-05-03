from contextlib import asynccontextmanager
from datetime import datetime
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorDatabase

from .core.database import connect_to_mongo, close_mongo_connection, get_db
from .core.config import settings
from .services.predictor import get_prediction, get_batch_predictions
from .services.features import compute_features
from .services.classifier import train_model
from .models.schemas import (
    HealthResponse, 
    PredictionResponse, 
    BatchPredictionResponse, 
    FeaturesResponse
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: connect to MongoDB and train classifier
    await connect_to_mongo()
    train_model()  # Train model on synthetic data
    print("MedAI AI microservice started. Model trained on synthetic data.")
    yield
    # Shutdown: close MongoDB connection
    await close_mongo_connection()


# Create FastAPI app
app = FastAPI(
    title="MedAI AI Microservice",
    description="Medication adherence monitoring AI microservice",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware (allow all origins for internal microservice)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return {"detail": str(exc)}


# Health endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="ok",
        model="logistic_regression",
        timestamp=datetime.utcnow()
    )


# Predict single patient
@app.get("/predict/{patient_id}", response_model=PredictionResponse)
async def predict_patient(
    patient_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    """Get prediction for a specific patient"""
    try:
        prediction = await get_prediction(patient_id, db)
        return PredictionResponse(**prediction)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Batch predict all patients
@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    """Get predictions for all patients with dose logs"""
    try:
        batch_result = await get_batch_predictions(db)
        return BatchPredictionResponse(**batch_result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Get raw features for debugging
@app.get("/features/{patient_id}", response_model=FeaturesResponse)
async def get_patient_features(
    patient_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    """Get raw features for a specific patient (useful for debugging)"""
    try:
        features = await compute_features(patient_id, db)
        return FeaturesResponse(**features)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.port,
        reload=True
    )
