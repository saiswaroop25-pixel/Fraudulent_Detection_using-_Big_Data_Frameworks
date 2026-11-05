# 🔍 Fraudulent Transaction Detection Using Big Data Frameworks

<p align="center">
  <strong>A Distributed Big Data Pipeline for Detecting Fraudulent Financial Transactions</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Apache%20Spark-3.5.0-orange?logo=apachespark" />
  <img src="https://img.shields.io/badge/Apache%20Kafka-Streaming-black?logo=apachekafka" />
  <img src="https://img.shields.io/badge/PostgreSQL-14-blue?logo=postgresql" />
  <img src="https://img.shields.io/badge/Docker-Compose-blue?logo=docker" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit" />
</p>

## 📌 Overview

Financial fraud is a major challenge in digital banking and online payment systems. With the increasing volume of financial transactions, traditional fraud detection techniques often struggle to process large datasets efficiently and identify suspicious activities.

This project implements a **Big Data-based Fraudulent Transaction Detection System** that combines distributed data processing, real-time data streaming, and machine learning to identify potentially fraudulent financial transactions.

The system uses Apache Kafka for transaction streaming, Apache Spark for distributed processing and machine learning, and PostgreSQL for storing prediction results. An interactive Streamlit dashboard provides transaction analytics, fraud visualization, and manual transaction classification.

The project demonstrates how Big Data frameworks can be integrated to develop a scalable fraud detection pipeline.

## 🎯 Project Objectives

- Process large volumes of financial transaction data using Big Data technologies.
- Implement real-time transaction streaming using Apache Kafka.
- Apply distributed data processing using Apache Spark.
- Train a Random Forest classification model using PySpark MLlib.
- Identify potentially fraudulent transactions through machine learning.
- Store prediction results in PostgreSQL.
- Visualize transaction patterns and fraud statistics through an interactive dashboard.
- Provide an interactive interface for classifying individual transactions.

## 🏗️ System Architecture

The project follows a distributed data processing architecture consisting of two major workflows: model training and transaction prediction.

### Architecture Diagram

```mermaid
flowchart TD
    A[Financial Transaction Dataset] --> B[Data Preparation]
    B --> C[Training and Testing Split]

    C --> D[Kafka Training Producer]
    D --> E[Kafka Training Topic]
    E --> F[Apache Spark]

    F --> G[Data Preprocessing]
    G --> H[Random Forest - PySpark MLlib]
    H --> I[Trained ML Pipeline]
    
    C --> J[Kafka Testing Producer]
    J --> K[Live Transactions Topic]
    K --> L[Apache Spark Streaming]
    I --> L

    L --> M[Fraud Prediction]
    M --> N[PostgreSQL Database]
    N --> O[Streamlit Analytics Dashboard]
```

### Workflow Explanation

**Phase 1: Data Preparation**
- Load the financial transaction dataset.
- Randomly sample 5% of the original dataset.
- Split the sampled dataset into 80% training and 20% testing subsets.
- Save the prepared datasets as `fraudtrain.csv` and `fraudtest.csv`.

**Phase 2: Model Training**
- The Kafka training producer reads the training dataset.
- Transactions are published to the `training_transactions` Kafka topic.
- Apache Spark consumes the transaction stream.
- Data is cleaned and converted into appropriate data types.
- Categorical transaction types are indexed and one-hot encoded.
- A Random Forest classifier is trained using PySpark MLlib.
- The trained pipeline is saved for subsequent predictions.

**Phase 3: Transaction Prediction**
- The testing producer streams transactions to the `live_transactions` Kafka topic.
- Apache Spark Structured Streaming consumes the incoming transactions.
- The previously trained model classifies each transaction.
- Predictions are written into PostgreSQL.

**Phase 4: Visualization and Analysis**
- The Streamlit dashboard retrieves prediction records from PostgreSQL.
- Fraudulent and non-fraudulent transactions are analyzed.
- Interactive visualizations provide insights into transaction patterns.
- Users can manually enter transaction details and obtain fraud classifications through the dashboard.

## 🛠️ Technologies Used

| Technology | Application |
|---|---|
| Python | Programming language |
| Apache Kafka | Transaction data streaming |
| Apache Spark | Distributed data processing |
| PySpark MLlib | Random Forest classification |
| Scikit-learn | Separate classifier application model |
| PostgreSQL | Prediction storage |
| Docker & Docker Compose | Containerized infrastructure |
| Streamlit | Interactive dashboard |
| Plotly | Data visualization |
| FastAPI | Optional REST-based classification API |
| Tableau | Transaction data visualization |

## ✨ Key Features

### 1. Distributed Data Processing
- Processes transaction records using Apache Spark.
- Uses Spark DataFrames for data transformation.
- Supports streaming transaction processing through Spark Structured Streaming.

### 2. Real-Time Transaction Streaming
- Kafka producers publish transaction records.
- Separate Kafka topics are used for training and prediction.
- Simulates transaction streaming with configurable delays.

### 3. Machine Learning-Based Fraud Detection
- Implements a Random Forest classification algorithm.
- Uses PySpark MLlib for distributed model training.
- Applies StringIndexer and OneHotEncoder for categorical feature processing.
- Uses VectorAssembler to combine input features.

### 4. Database Integration
- Stores transaction predictions in PostgreSQL.
- Maintains transaction information and prediction status.
- Supports SQL-based querying and CSV export.

### 5. Interactive Streamlit Dashboard

The dashboard provides two primary modules:

**Data Visualization**
- Total transaction count.
- Number of predicted fraudulent transactions.
- Fraud percentage.
- Total transaction amount.
- Fraudulent transaction amount.
- Fraud versus non-fraud distribution.
- Transaction amount analysis.
- Transaction type analysis.
- Time-based transaction analysis.
- Downloadable transaction records.

**Fraud Classifier**
- Interactive transaction input form.
- Transaction amount and balance details.
- Transaction type selection.
- Instant fraud classification.
- Prediction confidence visualization.
- Automatic saving of predictions.
- Prediction management and filtering.

### 6. REST API Integration

The repository also contains an optional FastAPI-based classifier.

- `GET /` serves the HTML interface.
- `POST /classify` accepts transaction details and returns a fraud classification with confidence.

## 📂 Project Structure

```text
Fraudulent_Detection_using-_Big_Data_Frameworks/
│
├── Final_project/
│   ├── prepare_data.py
│   ├── steps.txt
│   └── docker-compose.yml
│
├── Spark/
│   ├── app.py
│   └── model/
│       └── Trained Spark ML pipeline
│
├── kafka/
│   ├── producer_train.py
│   ├── producer_test.py
│   └── requirements.txt
│
├── sql/
│   └── init.sql
│
├── Fraud_classifier_app/
│   ├── main.py
│   ├── index.html
│   ├── streamlit_app.py
│   ├── train_model.py
│   ├── fraud_model.joblib
│   ├── fraudulent_results.csv
│   ├── requirements.txt
│   └── README_STREAMLIT.md
│
├── Final.twb
├── Fradulent_BDA.twb
├── Fraudulent_BDA_140.twb
├── Farudulent Transaction Project.drawio
├── docker-compose.yml
└── README.md
```

## 📊 Dataset

This project uses a financial transaction dataset with the following attributes:

| Attribute | Description |
|---|---|
| step | Time step of the transaction |
| type | Transaction type |
| amount | Transaction amount |
| nameOrig | Originating account identifier |
| oldbalanceOrg | Originating account balance before transaction |
| newbalanceOrig | Originating account balance after transaction |
| nameDest | Destination account identifier |
| oldbalanceDest | Destination account balance before transaction |
| newbalanceDest | Destination account balance after transaction |
| isFraud | Actual fraud label |
| isFlaggedFraud | Existing fraud flag |

The target variable is `isFraud`, which indicates whether a transaction is fraudulent.

**Note:** The original dataset is not included in the repository. Place the downloaded dataset in the `data/` directory before executing the preparation script.

Expected dataset filename:

```text
data/
└── PS_20174392719_1491204439457_log.csv
```

## ⚙️ Installation and Setup

### Prerequisites

Ensure the following are installed:

- Python 3.x
- Docker Desktop
- Docker Compose
- Git
- Apache Kafka-compatible Python client dependencies

### Step 1: Clone the Repository

```bash
git clone https://github.com/saiswaroop25-pixel/Fraudulent_Detection_using-_Big_Data_Frameworks.git
```

Navigate into the project:

```bash
cd Fraudulent_Detection_using-_Big_Data_Frameworks
```

### Step 2: Prepare the Dataset

Create a `data` directory and place the original dataset inside it.

Install the required Python packages:

```bash
pip install pandas scikit-learn
```

Run the data preparation script:

```bash
python Final_project/prepare_data.py
```

This generates:

```text
data/
├── fraudtrain.csv
└── fraudtest.csv
```

### Step 3: Install Kafka Dependencies

```bash
pip install -r kafka/requirements.txt
```

### Step 4: Configure Docker Compose

Before starting the infrastructure, ensure the Spark volume in `docker-compose.yml` points to the actual case-sensitive directory:

```yaml
volumes:
  - ./Spark:/home/jovyan/work/app
  - ./data:/home/jovyan/work/data
```

The repository uses `Spark` with a capital S. This matters on Linux-based Docker environments.

### Step 5: Start the Big Data Infrastructure

Start the containers:

```bash
docker compose up -d
```

Check the running services:

```bash
docker compose ps
```

The infrastructure includes:

- Zookeeper
- Apache Kafka
- PostgreSQL
- Apache Spark with Jupyter Notebook

## 🚀 Running the Project

The complete pipeline is executed in two phases.

### Phase 1: Model Training

**Terminal 1 – Start the Kafka Training Producer**

```bash
python kafka/producer_train.py
```

The producer streams training transactions to the `training_transactions` topic.

Wait until the terminal displays:

```text
Training data streaming complete.
```

**Terminal 2 – Execute the Spark Training Job**

```bash
docker compose exec spark spark-submit \
--packages org.postgresql:postgresql:42.5.0,org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 \
/home/jovyan/work/app/app.py train
```

Spark processes the training transactions and trains the Random Forest model.

The trained model is saved in the Spark model directory.

### Phase 2: Fraud Prediction

**Terminal 1 – Start the Testing Producer**

```bash
python kafka/producer_test.py
```

This publishes testing transactions to the `live_transactions` Kafka topic.

Keep this producer running.

**Terminal 2 – Start the Spark Prediction Pipeline**

```bash
docker compose exec spark spark-submit \
--packages org.postgresql:postgresql:42.5.0,org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 \
/home/jovyan/work/app/app.py predict
```

Spark consumes the incoming transactions, applies the trained model, and stores prediction results in PostgreSQL.

## 🗄️ Database Operations

Connect to PostgreSQL:

```bash
docker compose exec postgres psql -U frauduser -d fraud_detection
```

View all predicted transactions:

```sql
SELECT * FROM fraudulent_transactions;
```

Retrieve only predicted fraudulent transactions:

```sql
SELECT *
FROM fraudulent_transactions
WHERE prediction = 1;
```

Count fraudulent transactions:

```sql
SELECT COUNT(*)
FROM fraudulent_transactions
WHERE prediction = 1;
```

Calculate the total number of processed transactions:

```sql
SELECT COUNT(*)
FROM fraudulent_transactions;
```

Export prediction results:

```bash
docker compose exec -T postgres psql \
-U frauduser -d fraud_detection \
-c "COPY fraudulent_transactions TO STDOUT WITH CSV HEADER" \
> fraudulent_results.csv
```

## 📈 Running the Streamlit Dashboard

Navigate to the classifier application:

```bash
cd Fraud_classifier_app
```

Install its dependencies:

```bash
pip install -r requirements.txt
```

Ensure the trained classifier file `fraud_model.joblib` is available.

Launch the dashboard:

```bash
streamlit run streamlit_app.py
```

Open the application:

```text
http://localhost:8501
```

The dashboard provides interactive transaction analytics and a manual fraud classification interface.

The application uses PostgreSQL as its primary data source and supports a CSV fallback when the database is unavailable.

## 🔌 Optional: Running the FastAPI Application

From the `Fraud_classifier_app` directory:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn main:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

The classification endpoint is:

```text
POST /classify
```

Example request:

```json
{
  "step": 10,
  "type": "TRANSFER",
  "amount": 5000,
  "oldbalanceOrg": 10000,
  "newbalanceOrig": 5000,
  "oldbalanceDest": 2000,
  "newbalanceDest": 7000
}
```

The API returns the predicted class, confidence, and fraud indicator.

## 📊 Visualization and Analysis

The repository includes Tableau workbooks for transaction analysis and visualization.

Available workbook files:

- `Final.twb`
- `Fradulent_BDA.twb`
- `Fraudulent_BDA_140.twb`

These can be opened using Tableau Desktop.

## 🧹 Stopping the Project

Stop the running containers:

```bash
docker compose down
```

To remove the associated Docker volumes as well:

```bash
docker compose down -v
```

**Warning:** Removing volumes also deletes the persisted PostgreSQL database contents.

## 🔮 Future Enhancements

Potential improvements to the current implementation include:

- Advanced fraud detection using XGBoost and other ensemble models.
- Handling severe class imbalance through SMOTE and class weighting.
- Model evaluation using Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
- Real-time fraud alerts through email or notification services.
- Deployment using cloud-based Big Data infrastructure.
- Advanced fraud pattern detection using anomaly detection algorithms.
- Model monitoring and automated retraining.
- Improved Kafka scalability through multiple partitions and consumer groups.

## ⚠️ Important Notes

- The original transaction dataset must be downloaded separately.
- The Spark pipeline and the Scikit-learn classifier application use separate model artifacts.
- The Streamlit application requires the `fraud_model.joblib` file.
- The training script for the Scikit-learn classifier currently contains a machine-specific Windows dataset path and may need adjustment before retraining on another computer.
- The Docker Compose Spark volume must match the repository's `Spark` directory capitalization.
- The current Random Forest implementation does not report a formal model evaluation benchmark. Prediction accuracy and production readiness should not be assumed.

## 👨‍💻 Author

**Sai Swaroop Talasu**

GitHub: [@saiswaroop25-pixel](https://github.com/saiswaroop25-pixel)

Project Repository: [Fraudulent Detection Using Big Data Frameworks](https://github.com/saiswaroop25-pixel/Fraudulent_Detection_using-_Big_Data_Frameworks)

---

<p align="center">
  <strong>Built with Python, Apache Kafka, Apache Spark, PostgreSQL and Machine Learning.</strong>
</p>

<p align="center">
  If you find this project useful, consider giving the repository a ⭐.
</p>
