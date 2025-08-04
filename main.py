from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

# Create FastAPI app instance
app = FastAPI(
    title="California Housing Price Predictor API",
    description="An API to predict housing prices in California using an ElasticNet model.",
    version="1.0"
)

# --- Pydantic Model for Input Validation ---
# This ensures that the incoming request body matches the expected format.
# The feature names must match the columns in the training data.
class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float
    
    # Example for API documentation
    class Config:
        schema_extra = {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.984127,
                "AveBedrms": 1.02381,
                "Population": 322.0,
                "AveOccup": 2.555556,
                "Latitude": 37.88,
                "Longitude": -122.23
            }
        }

# --- Model Loading ---
# Load the model artifact once when the application starts.
# DVC will need to pull this file before the server starts.
try:
    model = joblib.load("models/model.joblib")
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Model file not found. Please run `dvc pull` to fetch the model.")
    model = None

# --- API Endpoints ---
@app.get("/")
def read_root():
    """A simple endpoint to check if the API is running."""
    return {"status": "ok", "message": "Welcome to the Housing Price Predictor API!"}

@app.post("/predict")
def predict_price(features: HouseFeatures):
    """
    Predicts the median house value based on input features.
    """
    if model is None:
        return {"error": "Model is not loaded. Cannot make predictions."}
        
    # Convert the Pydantic model to a pandas DataFrame
    # The feature names must be in the same order as the training data
    input_data = pd.DataFrame([features.dict()])
    
    # Make a prediction
    prediction = model.predict(input_data)
    
    # Return the prediction in a JSON response
    return {"predicted_median_house_value": prediction[0]}

# To run this API server:
# 1. Make sure 'models/model.joblib' exists. If not, run `dvc pull`.
# 2. In your terminal, run: uvicorn main:app --reload