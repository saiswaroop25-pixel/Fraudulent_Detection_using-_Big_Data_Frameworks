CREATE TABLE IF NOT EXISTS fraudulent_transactions (
    id SERIAL PRIMARY KEY,
    step INT,
    type VARCHAR(50),
    amount DOUBLE PRECISION,
    oldbalanceOrg DOUBLE PRECISION,
    newbalanceOrig DOUBLE PRECISION,
    nameDest VARCHAR(255),
    oldbalanceDest DOUBLE PRECISION,
    newbalanceDest DOUBLE PRECISION,
    prediction INT,
    processing_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

