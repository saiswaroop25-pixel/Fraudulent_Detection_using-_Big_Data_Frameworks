# Fraud Detection Streamlit Dashboard

A comprehensive Streamlit application for visualizing fraud detection results and classifying new transactions in real-time.

## Features

### 📊 Data Visualization
- **Overview Metrics**: Total transactions, fraud cases, total amounts, and fraud amounts
- **Distribution Analysis**: Pie charts and bar charts showing fraud vs non-fraud distribution
- **Amount Analysis**: Box plots, histograms, and average amount comparisons
- **Transaction Type Analysis**: Distribution by type and fraud rates by transaction type
- **Time Analysis**: Fraud trends over time and hourly transaction patterns
- **Data Table**: Complete dataset view with download functionality
- **Key Insights**: Automated insights generation from the data

### 🔮 Fraud Classifier
- **Interactive Form**: Input transaction details (step, type, amount, balances)
- **Real-time Prediction**: Instant fraud classification with confidence scores
- **Probability Visualization**: Visual breakdown of prediction probabilities
- **Auto-save**: New predictions are automatically saved to the active data store
- **Manage Predictions**: Filter, review, and delete records directly from the UI

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Ensure you have a trained model:
   - If `fraud_model.joblib` doesn't exist, run `train_model.py` first:
   ```bash
   python train_model.py
   ```

3. Make sure PostgreSQL is running (via Docker compose or a local instance):
   ```bash
   docker-compose up -d postgres
   ```
   The app expects the database `fraud_detection` with user `frauduser` / password `fraudpassword`.

## Running the Application

Navigate to the `Fraud_classifier_app` folder and run:

```bash
streamlit run streamlit_app.py
```

The application will open in your default web browser at `http://localhost:8501`

## Usage

### Viewing Visualizations
1. Select "📊 Data Visualization" from the sidebar
2. Explore different tabs to see various insights
3. Use the "🔄 Refresh Data" button to reload the latest data
4. Check the data source badge to confirm whether the dashboard is reading from PostgreSQL or the CSV fallback

### Classifying Transactions
1. Select "🔮 Fraud Classifier" from the sidebar
2. Fill in the transaction details:
   - **Step**: Time step of the transaction (1-1000)
   - **Transaction Type**: TRANSFER, CASH_OUT, PAYMENT, CASH_IN, or DEBIT
   - **Amount**: Transaction amount
   - **Old Balance Origin**: Balance before transaction
   - **New Balance Origin**: Balance after transaction
   - **Old Balance Destination**: Destination balance before
   - **New Balance Destination**: Destination balance after
   - **Destination Name**: Account identifier
3. Click "🔍 Classify Transaction"
4. View the prediction result and confidence scores
5. The prediction is saved to PostgreSQL (or CSV if the database is unavailable), and visualizations will update on refresh
6. Use the "Manage Predictions" section to filter, bulk-delete, or quickly remove specific records

## Data Sources

- **Primary**: PostgreSQL table `fraudulent_transactions`
  - Columns: `id`, `step`, `type`, `amount`, `oldbalanceorg`, `newbalanceorig`, `namedest`, `oldbalancedest`, `newbalancedest`, `prediction`, `processing_time`
  - The Spark prediction pipeline appends rows here in real time.
- **Fallback**: `fraudulent_results.csv` in the app directory
  - Automatically used if the database connection fails
  - The app surfaces warnings when operating in fallback mode

You can override the defaults with environment variables:
```
DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD, FRAUD_CSV_PATH
```

## Notes

- New predictions are written to PostgreSQL when available; the app falls back to the CSV file if needed
- Visualizations update automatically after refreshing data or rerunning the dashboard
- When running Spark predictions, ensure PostgreSQL is up so the dashboard captures new rows in real time
- The model expects specific column names (camelCase) which are handled automatically

