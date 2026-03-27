from fastapi import FastAPI
from fastapi.responses import FileResponse # Import this
from pydantic import BaseModel
import pandas as pd
import joblib

# Initialize the FastAPI app
app = FastAPI()

# Load the trained model pipeline
model_pipeline = joblib.load('fraud_model.joblib')

# Define the input data model using Pydantic
class TransactionData(BaseModel):
    step: int
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    type: str  # e.g., "PAYMENT", "CASH_OUT"

# --- NEW ENDPOINT TO SERVE THE HTML FILE ---
@app.get("/")
async def get_ui():
    return FileResponse('index.html')

# Define the classification endpoint
@app.post("/classify")
def classify_transaction(transaction: TransactionData):
    
    # 1. Convert the input data into a pandas DataFrame
    input_data = pd.DataFrame([transaction.model_dump()])
    
    # 2. Use the loaded model to make a prediction
    prediction = model_pipeline.predict(input_data)[0]
    
    # 3. Get the prediction probability
    probability = model_pipeline.predict_proba(input_data)[0]
    
    # 4. Format the result
    if prediction == 1:
        result_label = "Fraud"
        confidence = probability[1]
    else:
        result_label = "Not Fraud"
        confidence = probability[0]

    # 5. Return the result as JSON
    return {
        "prediction": result_label,
        "confidence": f"{confidence:.2%}",
        "is_fraud": int(prediction) # 0 or 1
    }