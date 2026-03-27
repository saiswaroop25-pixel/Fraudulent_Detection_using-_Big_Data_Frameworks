import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

print("Loading training data from data/fraudtrain.csv...")
# Use the same data your Spark job used
try:
    df = pd.read_csv('C:/Users/Dissertation/Desktop/sem5/Bigdata/Final_project/Fraud_classifier_app/data/fraudtrain.csv')
except FileNotFoundError:
    print("Error: Could not find 'fraudtrain.csv'.")
    print("Please ensure this app folder is next to your 'fraud_pipeline' folder, or update the path.")
    exit()

print(f"Loaded {len(df)} rows.")

# --- Define Features (must match Spark job) ---
# We will one-hot encode the 'type' column
categorical_features = ['type']
# These are the numeric features your Spark model used
numeric_features = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']

# Define the target variable
target = 'isFraud'

# Drop rows with missing essential data
df = df.dropna(subset=categorical_features + numeric_features + [target])

# --- Create the Preprocessing and Model Pipeline ---

# 1. Create a transformer for preprocessing
# OneHotEncoder will handle the 'type' column
# 'passthrough' will let the numeric features be used as-is
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 2. Create the model
# We use the same algorithm as your Spark app
rf_model = RandomForestClassifier(n_estimators=20, random_state=42)

# 3. Create the full pipeline
# This pipeline will first preprocess the data, then feed it to the model
model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                 ('classifier', rf_model)])

# --- Train the Model ---
X = df[numeric_features + categorical_features]
y = df[target]

print("Training the scikit-learn model...")
model_pipeline.fit(X, y)
print("Model training complete.")

# --- Save the Model ---
model_filename = 'fraud_model.joblib'
joblib.dump(model_pipeline, model_filename)
print(f"Model saved to {model_filename}")

print("\nTo run the API, use the following commands:")
print("pip install -r requirements.txt")
print("uvicorn main:app --reload")