import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import psycopg2
from psycopg2 import OperationalError, Error as PsycopgError

# Page configuration
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .fraud-alert {
        background-color: #ff6b6b;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-weight: bold;
        text-align: center;
    }
    .no-fraud {
        background-color: #51cf66;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-weight: bold;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Database configuration and fallbacks
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "fraud_detection"),
    "user": os.getenv("DB_USER", "frauduser"),
    "password": os.getenv("DB_PASSWORD", "fraudpassword"),
}
CSV_FALLBACK_PATH = os.getenv("FRAUD_CSV_PATH", "fraudulent_results.csv")

# Load model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('fraud_model.joblib')
        return model
    except FileNotFoundError:
        st.error("Model file 'fraud_model.joblib' not found. Please train the model first.")
        return None

# Helper functions for data loading and persistence

def load_csv_with_encoding(csv_path: str) -> pd.DataFrame:
    """Helper function to load CSV with proper encoding detection."""
    if not os.path.exists(csv_path):
        return pd.DataFrame()

    try:
        with open(csv_path, 'rb') as f:
            bom = f.read(2)
            if bom == b'\xff\xfe':
                encoding = 'utf-16-le'
            elif bom == b'\xfe\xff':
                encoding = 'utf-16-be'
            else:
                encoding = 'utf-8-sig'

        df = pd.read_csv(csv_path, encoding=encoding)
    except (UnicodeDecodeError, UnicodeError):
        encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16']
        df = None

        for enc in encodings:
            try:
                df = pd.read_csv(csv_path, encoding=enc)
                break
            except (UnicodeDecodeError, UnicodeError):
                continue

        if df is None:
            df = pd.DataFrame()

    return df

def save_csv(df: pd.DataFrame, csv_path: str) -> None:
    """Helper function to save DataFrame to CSV with UTF-8 encoding."""
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

def get_db_connection():
    """Create a new PostgreSQL connection using configured credentials."""
    return psycopg2.connect(**DB_CONFIG)

@st.cache_data(ttl=15, show_spinner=False)
def load_data():
    """Load prediction data, preferring PostgreSQL with CSV fallback."""
    csv_path = CSV_FALLBACK_PATH
    try:
        with get_db_connection() as conn:
            query = (
                """
                SELECT id, step, type, amount, oldbalanceorg, newbalanceorig,
                       namedest, oldbalancedest, newbalancedest, prediction, processing_time
                FROM fraudulent_transactions
                ORDER BY id;
                """
            )
            df = pd.read_sql(query, conn)

        if not df.empty and 'processing_time' in df.columns:
            df['processing_time'] = pd.to_datetime(df['processing_time'], errors='coerce')
        df.columns = df.columns.str.lower()
        if 'prediction' in df.columns:
            df['prediction'] = pd.to_numeric(df['prediction'], errors='coerce').fillna(0).astype(int)
        return {"df": df, "source": "database", "error": None}
    except (OperationalError, PsycopgError, Exception) as db_exc:
        error_message = str(db_exc)
        df = load_csv_with_encoding(csv_path)
        if not df.empty:
            if 'processing_time' in df.columns:
                df['processing_time'] = pd.to_datetime(df['processing_time'], errors='coerce')
            df.columns = df.columns.str.lower()
            if 'prediction' in df.columns:
                df['prediction'] = pd.to_numeric(df['prediction'], errors='coerce').fillna(0).astype(int)
            return {"df": df, "source": "csv", "error": error_message}
        return {"df": pd.DataFrame(), "source": "unavailable", "error": error_message}

def save_new_prediction_to_csv(new_row: dict) -> dict:
    """Persist a prediction to the CSV fallback file."""
    csv_path = CSV_FALLBACK_PATH
    try:
        existing_df = load_csv_with_encoding(csv_path)
        new_entry = new_row.copy()

        if 'processing_time' not in new_entry or new_entry['processing_time'] is None:
            new_entry['processing_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
        elif isinstance(new_entry['processing_time'], datetime):
            new_entry['processing_time'] = new_entry['processing_time'].strftime('%Y-%m-%d %H:%M:%S.%f')
        else:
            new_entry['processing_time'] = str(new_entry['processing_time'])

        if not existing_df.empty and 'id' in existing_df.columns:
            next_id = int(pd.to_numeric(existing_df['id'], errors='coerce').fillna(0).max()) + 1
        else:
            next_id = 1 if existing_df.empty else int(existing_df.index.max()) + 1

        new_entry['id'] = next_id
        updated_df = pd.concat([existing_df, pd.DataFrame([new_entry])], ignore_index=True)
        save_csv(updated_df, csv_path)
        load_data.clear()
        return {"id": next_id, "source": "csv", "error": None}
    except Exception as csv_exc:
        return {"id": None, "source": "csv", "error": str(csv_exc)}

def save_new_prediction(new_row: dict) -> dict:
    """Persist a prediction, prioritising PostgreSQL with CSV fallback."""
    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            insert_query = (
                """
                INSERT INTO fraudulent_transactions
                    (step, type, amount, oldbalanceorg, newbalanceorig, namedest,
                     oldbalancedest, newbalancedest, prediction, processing_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """
            )
            values = (
                new_row['step'],
                new_row['type'],
                new_row['amount'],
                new_row['oldbalanceorg'],
                new_row['newbalanceorig'],
                new_row['namedest'],
                new_row['oldbalancedest'],
                new_row['newbalancedest'],
                new_row['prediction'],
                new_row.get('processing_time') or datetime.now(),
            )
            cur.execute(insert_query, values)
            inserted_id = cur.fetchone()[0]

        conn.commit()
        load_data.clear()
        return {"id": int(inserted_id), "source": "database", "error": None}
    except (OperationalError, PsycopgError, Exception) as db_exc:
        if conn:
            conn.rollback()
        fallback_result = save_new_prediction_to_csv(new_row)
        fallback_result["error"] = str(db_exc) if fallback_result["error"] is None else fallback_result["error"]
        return fallback_result
    finally:
        if conn:
            conn.close()

def delete_rows_from_csv(row_ids: list[int]) -> dict:
    """Delete records from the CSV fallback file."""
    csv_path = CSV_FALLBACK_PATH
    try:
        df = load_csv_with_encoding(csv_path)
        if df.empty:
            return {"count": 0, "source": "csv", "error": None}

        if 'id' in df.columns:
            df['id'] = pd.to_numeric(df['id'], errors='coerce').astype('Int64')
            mask = ~df['id'].isin(row_ids)
            deleted_count = len(df) - mask.sum()
            df = df[mask]
        else:
            original_len = len(df)
            df = df.drop(index=[idx for idx in row_ids if idx in df.index])
            deleted_count = original_len - len(df)

        if deleted_count > 0:
            save_csv(df, csv_path)
            load_data.clear()
        return {"count": int(deleted_count), "source": "csv", "error": None}
    except Exception as csv_exc:
        return {"count": 0, "source": "csv", "error": str(csv_exc)}

def delete_rows(row_ids) -> dict:
    """Delete records, prioritising PostgreSQL with CSV fallback."""
    if isinstance(row_ids, (int, str)):
        row_ids = [row_ids]

    row_ids = [int(rid) for rid in row_ids]
    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM fraudulent_transactions WHERE id = ANY(%s)",
                (row_ids,),
            )
            deleted_count = cur.rowcount or 0

        conn.commit()
        if deleted_count > 0:
            load_data.clear()
        return {"count": int(deleted_count), "source": "database", "error": None}
    except (OperationalError, PsycopgError, Exception) as db_exc:
        if conn:
            conn.rollback()
        fallback_result = delete_rows_from_csv(row_ids)
        fallback_result["error"] = str(db_exc) if fallback_result["error"] is None else fallback_result["error"]
        return fallback_result
    finally:
        if conn:
            conn.close()

# Main app
def main():
    st.markdown('<h1 class="main-header">🔍 Fraud Detection Dashboard</h1>', unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    if model is None:
        st.stop()
    
    # Load data
    df_payload = load_data()
    df = df_payload["df"]
    source = df_payload["source"]
    error = df_payload["error"]

    source_label_map = {
        "database": "PostgreSQL",
        "csv": "CSV fallback",
        "unavailable": "Unavailable",
    }
    active_source_label = source_label_map.get(source, "Unknown")

    if source == "database":
        st.sidebar.success(f"Data source: {active_source_label}")
    elif source == "csv":
        st.sidebar.warning(f"Data source: {active_source_label}. Live Spark updates require PostgreSQL.")
        if error:
            st.sidebar.caption(f"Database issue: {error}")
    else:
        st.sidebar.error(f"Data source: {active_source_label}")
        if error:
            st.error(f"Unable to load data from PostgreSQL. Details: {error}")
        else:
            st.error("Unable to load prediction data from PostgreSQL or the CSV fallback.")

    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a page", ["📊 Data Visualization", "🔮 Fraud Classifier"])

    # Refresh button in sidebar
    if st.sidebar.button("🔄 Refresh Data"):
        load_data.clear()
        st.rerun()

    if page == "📊 Data Visualization":
        show_visualizations(df, source, error)
    else:
        show_classifier(df, model, source, error)

def show_visualizations(df, data_source, data_error=None):
    """Display data visualizations and insights"""

    source_label = {
        "database": "PostgreSQL",
        "csv": "CSV fallback",
        "unavailable": "Unavailable",
    }.get(data_source, "Unknown")
    st.caption(f"Data source: {source_label}")
    if data_source != "database" and data_error:
        st.warning("Using fallback data source. Database connectivity issue: {}".format(data_error))

    if df.empty:
        st.warning("No data available. Please use the Fraud Classifier to add predictions.")
        return
    
    st.header("📊 Data Overview & Insights")
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_transactions = len(df)
    fraud_count = df['prediction'].sum() if 'prediction' in df.columns else 0
    fraud_rate = (fraud_count / total_transactions * 100) if total_transactions > 0 else 0
    total_amount = df['amount'].sum() if 'amount' in df.columns else 0
    fraud_amount = df[df['prediction'] == 1]['amount'].sum() if 'prediction' in df.columns and len(df[df['prediction'] == 1]) > 0 else 0
    
    with col1:
        st.metric("Total Transactions", f"{total_transactions:,}")
    with col2:
        st.metric("Fraud Cases", f"{fraud_count:,}", f"{fraud_rate:.2f}%")
    with col3:
        st.metric("Total Amount", f"${total_amount:,.2f}")
    with col4:
        st.metric("Fraud Amount", f"${fraud_amount:,.2f}")
    
    st.divider()
    
    # Visualization tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Distribution Analysis", 
        "💰 Amount Analysis", 
        "🔄 Transaction Types", 
        "⏰ Time Analysis",
        "📋 Data Table"
    ])
    
    with tab1:
        st.subheader("Fraud vs Non-Fraud Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart
            if 'prediction' in df.columns:
                fraud_counts = df['prediction'].value_counts()
                labels = ['Non-Fraud' if idx == 0 else 'Fraud' for idx in fraud_counts.index]
                fig_pie = px.pie(
                    values=fraud_counts.values,
                    names=labels,
                    title="Fraud Distribution",
                    color_discrete_map={'Fraud': '#ff6b6b', 'Non-Fraud': '#51cf66'}
                )
                st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Bar chart
            if 'prediction' in df.columns:
                fraud_counts = df['prediction'].value_counts().sort_index()
                labels = ['Non-Fraud', 'Fraud']
                fig_bar = px.bar(
                    x=labels,
                    y=[fraud_counts.get(0, 0), fraud_counts.get(1, 0)],
                    title="Fraud Count Comparison",
                    color=labels,
                    color_discrete_map={'Fraud': '#ff6b6b', 'Non-Fraud': '#51cf66'}
                )
                fig_bar.update_layout(showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)
    
    with tab2:
        st.subheader("Transaction Amount Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            # Amount distribution by fraud status
            if 'prediction' in df.columns and 'amount' in df.columns:
                fig_box = px.box(
                    df,
                    x='prediction',
                    y='amount',
                    color='prediction',
                    title="Amount Distribution by Fraud Status",
                    labels={'prediction': 'Fraud Status', 'amount': 'Amount'},
                    color_discrete_map={0: '#51cf66', 1: '#ff6b6b'}
                )
                fig_box.update_xaxes(tickvals=[0, 1], ticktext=['Non-Fraud', 'Fraud'])
                st.plotly_chart(fig_box, use_container_width=True)
        
        with col2:
            # Average amount by fraud status
            if 'prediction' in df.columns and 'amount' in df.columns:
                avg_amounts = df.groupby('prediction')['amount'].mean()
                fig_avg = px.bar(
                    x=['Non-Fraud', 'Fraud'],
                    y=[avg_amounts.get(0, 0), avg_amounts.get(1, 0)],
                    title="Average Amount by Fraud Status",
                    color=['Non-Fraud', 'Fraud'],
                    color_discrete_map={'Fraud': '#ff6b6b', 'Non-Fraud': '#51cf66'}
                )
                fig_avg.update_layout(showlegend=False, yaxis_title="Average Amount")
                st.plotly_chart(fig_avg, use_container_width=True)
        
        # Amount histogram
        if 'amount' in df.columns:
            st.subheader("Amount Distribution Histogram")
            fig_hist = px.histogram(
                df,
                x='amount',
                color='prediction' if 'prediction' in df.columns else None,
                nbins=50,
                title="Transaction Amount Distribution",
                labels={'amount': 'Amount', 'count': 'Frequency'},
                color_discrete_map={0: '#51cf66', 1: '#ff6b6b'} if 'prediction' in df.columns else None
            )
            st.plotly_chart(fig_hist, use_container_width=True)
    
    with tab3:
        st.subheader("Transaction Type Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            # Transaction type distribution
            if 'type' in df.columns:
                type_counts = df['type'].value_counts()
                fig_type = px.bar(
                    x=type_counts.index,
                    y=type_counts.values,
                    title="Transaction Type Distribution",
                    labels={'x': 'Transaction Type', 'y': 'Count'}
                )
                st.plotly_chart(fig_type, use_container_width=True)
        
        with col2:
            # Fraud rate by transaction type
            if 'type' in df.columns and 'prediction' in df.columns:
                fraud_by_type = df.groupby('type')['prediction'].agg(['sum', 'count'])
                fraud_by_type['fraud_rate'] = (fraud_by_type['sum'] / fraud_by_type['count'] * 100)
                fig_fraud_type = px.bar(
                    x=fraud_by_type.index,
                    y=fraud_by_type['fraud_rate'],
                    title="Fraud Rate by Transaction Type (%)",
                    labels={'x': 'Transaction Type', 'y': 'Fraud Rate (%)'}
                )
                st.plotly_chart(fig_fraud_type, use_container_width=True)
        
        # Cross-tabulation
        if 'type' in df.columns and 'prediction' in df.columns:
            st.subheader("Transaction Type vs Fraud Status")
            crosstab = pd.crosstab(df['type'], df['prediction'], margins=True)
            
            # Dynamically map column names based on what's present
            column_mapping = {}
            for col in crosstab.columns:
                if col == 'All':
                    column_mapping[col] = 'Total'
                elif col == 0:
                    column_mapping[col] = 'Non-Fraud'
                elif col == 1:
                    column_mapping[col] = 'Fraud'
                else:
                    column_mapping[col] = f'Value {col}'
            
            crosstab = crosstab.rename(columns=column_mapping)
            crosstab.index.name = 'Transaction Type'
            st.dataframe(crosstab, use_container_width=True)
    
    with tab4:
        st.subheader("Time-based Analysis")
        if 'processing_time' in df.columns:
            df_time = df.copy()
            df_time['date'] = df_time['processing_time'].dt.date
            df_time['hour'] = df_time['processing_time'].dt.hour
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Fraud over time
                if 'prediction' in df_time.columns:
                    daily_fraud = df_time.groupby('date')['prediction'].sum()
                    fig_time = px.line(
                        x=daily_fraud.index,
                        y=daily_fraud.values,
                        title="Fraud Cases Over Time",
                        labels={'x': 'Date', 'y': 'Number of Fraud Cases'}
                    )
                    st.plotly_chart(fig_time, use_container_width=True)
            
            with col2:
                # Transactions by hour
                if 'prediction' in df_time.columns:
                    hourly = df_time.groupby('hour').size()
                    fig_hour = px.bar(
                        x=hourly.index,
                        y=hourly.values,
                        title="Transactions by Hour",
                        labels={'x': 'Hour', 'y': 'Number of Transactions'}
                    )
                    st.plotly_chart(fig_hour, use_container_width=True)
        else:
            st.info("Time-based analysis requires 'processing_time' column in the dataset.")
    
    with tab5:
        st.subheader("Complete Data Table")
        st.dataframe(df, use_container_width=True, height=400)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Data as CSV",
            data=csv,
            file_name=f"fraudulent_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    # Key Insights Section
    st.divider()
    st.header("🔍 Key Insights")
    
    insights = []
    
    if 'prediction' in df.columns:
        fraud_rate = (df['prediction'].sum() / len(df)) * 100
        insights.append(f"**Fraud Rate**: {fraud_rate:.2f}% of all transactions are flagged as fraudulent.")
    
    if 'type' in df.columns and 'prediction' in df.columns:
        fraud_by_type = df.groupby('type')['prediction'].mean() * 100
        riskiest_type = fraud_by_type.idxmax()
        riskiest_rate = fraud_by_type.max()
        insights.append(f"**Riskiest Transaction Type**: {riskiest_type} with {riskiest_rate:.2f}% fraud rate.")
    
    if 'amount' in df.columns and 'prediction' in df.columns:
        fraud_avg = df[df['prediction'] == 1]['amount'].mean() if (df['prediction'] == 1).any() else 0
        normal_avg = df[df['prediction'] == 0]['amount'].mean() if (df['prediction'] == 0).any() else 0
        if fraud_avg > 0:
            insights.append(f"**Average Fraud Amount**: ${fraud_avg:,.2f} vs Normal: ${normal_avg:,.2f}")
    
    if 'step' in df.columns and 'prediction' in df.columns:
        fraud_by_step = df.groupby('step')['prediction'].mean() * 100
        riskiest_step = fraud_by_step.idxmax()
        insights.append(f"**Riskiest Time Step**: Step {riskiest_step} shows highest fraud activity.")
    
    for insight in insights:
        st.info(insight)

def show_classifier(df, model, data_source, data_error=None):
    """Display fraud classifier interface"""

    source_label = {
        "database": "PostgreSQL",
        "csv": "CSV fallback",
        "unavailable": "Unavailable",
    }.get(data_source, "Unknown")
    st.caption(f"Data source: {source_label}")
    if data_source != "database" and data_error:
        st.warning("Using fallback data source. Database connectivity issue: {}".format(data_error))

    st.header("🔮 Fraud Transaction Classifier")
    st.markdown("Enter transaction details below to classify if it's fraudulent or not.")

    # Input form
    with st.form("fraud_classifier_form"):
        col1, col2 = st.columns(2)

        with col1:
            step = st.number_input("Step", min_value=1, max_value=1000, value=1, help="Time step of the transaction")
            transaction_type = st.selectbox(
                "Transaction Type",
                options=["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
                help="Type of transaction"
            )
            amount = st.number_input("Amount", min_value=0.0, value=0.0, format="%.2f", help="Transaction amount")
            oldbalanceOrg = st.number_input("Old Balance Origin", min_value=0.0, value=0.0, format="%.2f", help="Balance before transaction")

        with col2:
            newbalanceOrig = st.number_input("New Balance Origin", min_value=0.0, value=0.0, format="%.2f", help="Balance after transaction")
            oldbalanceDest = st.number_input("Old Balance Destination", min_value=0.0, value=0.0, format="%.2f", help="Destination balance before")
            newbalanceDest = st.number_input("New Balance Destination", min_value=0.0, value=0.0, format="%.2f", help="Destination balance after")
            namedest = st.text_input("Destination Name", value="C123456789", help="Destination account identifier")

        submitted = st.form_submit_button("🔍 Classify Transaction", use_container_width=True)

    if submitted:
        # Prepare input data (using camelCase as expected by the model)
        input_data = pd.DataFrame({
            'step': [step],
            'type': [transaction_type],
            'amount': [amount],
            'oldbalanceOrg': [oldbalanceOrg],
            'newbalanceOrig': [newbalanceOrig],
            'oldbalanceDest': [oldbalanceDest],
            'newbalanceDest': [newbalanceDest]
        })

        # Make prediction
        try:
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0]

            # Display results
            st.divider()

            if prediction == 1:
                confidence = probability[1]
                st.markdown(f'<div class="fraud-alert">⚠️ FRAUD DETECTED - Confidence: {confidence:.2%}</div>', unsafe_allow_html=True)
            else:
                confidence = probability[0]
                st.markdown(f'<div class="no-fraud">✅ NOT FRAUD - Confidence: {confidence:.2%}</div>', unsafe_allow_html=True)

            # Show probability breakdown
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Non-Fraud Probability", f"{probability[0]:.2%}")
            with col2:
                st.metric("Fraud Probability", f"{probability[1]:.2%}")

            # Probability visualization
            fig_prob = go.Figure(data=[
                go.Bar(
                    x=['Non-Fraud', 'Fraud'],
                    y=[probability[0], probability[1]],
                    marker_color=['#51cf66', '#ff6b6b']
                )
            ])
            fig_prob.update_layout(
                title="Prediction Probabilities",
                yaxis_title="Probability",
                yaxis=dict(range=[0, 1])
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            # Save prediction
            new_row = {
                'step': step,
                'type': transaction_type,
                'amount': amount,
                'oldbalanceorg': oldbalanceOrg,
                'newbalanceorig': newbalanceOrig,
                'namedest': namedest,
                'oldbalancedest': oldbalanceDest,
                'newbalancedest': newbalanceDest,
                'prediction': int(prediction),
                'processing_time': datetime.now()
            }

            save_result = save_new_prediction(new_row)
            if save_result.get("id"):
                result_source_label = "PostgreSQL" if save_result.get("source") == "database" else "CSV fallback"
                st.success(f"✅ Prediction saved (ID {save_result['id']}) in {result_source_label}. Visualizations will update automatically.")
                if save_result.get("source") != "database":
                    fallback_msg = "Switched to CSV fallback because PostgreSQL insert failed."
                    if save_result.get("error"):
                        fallback_msg += f" Details: {save_result['error']}"
                    st.warning(fallback_msg)
                st.info("💡 Switch to 'Data Visualization' tab to see updated insights.")
            else:
                error_message = save_result.get("error") if isinstance(save_result, dict) else None
                st.error(f"❌ Unable to save prediction. {error_message or 'Please try again.'}")

        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

    # Show recent predictions with delete functionality
    if not df.empty:
        st.divider()
        st.subheader("📋 Manage Predictions")

        # Search and filter options
        col1, col2, col3 = st.columns(3)
        with col1:
            show_all = st.checkbox("Show All Records", value=False, help="Show all records instead of just recent 20")
        with col2:
            filter_type = st.selectbox("Filter by Type", options=["All"] + (df['type'].unique().tolist() if 'type' in df.columns else []))
        with col3:
            filter_prediction = st.selectbox("Filter by Prediction", options=["All", "Fraud", "Non-Fraud"])

        # Filter data
        display_df = df.copy()

        if filter_type != "All" and 'type' in display_df.columns:
            display_df = display_df[display_df['type'] == filter_type]

        if filter_prediction == "Fraud" and 'prediction' in display_df.columns:
            display_df = display_df[display_df['prediction'] == 1]
        elif filter_prediction == "Non-Fraud" and 'prediction' in display_df.columns:
            display_df = display_df[display_df['prediction'] == 0]

        # Limit display if not showing all
        if not show_all:
            display_df = display_df.tail(20)

        # Sort by ID descending (newest first)
        if 'id' in display_df.columns:
            display_df = display_df.sort_values('id', ascending=False)

        if len(display_df) > 0:
            # Prepare display columns
            display_columns = ['id', 'step', 'type', 'amount']
            if 'prediction' in display_df.columns:
                display_columns.append('prediction')
            if 'processing_time' in display_df.columns:
                display_columns.append('processing_time')

            display_data = display_df[display_columns].copy()

            # Map prediction values for display
            if 'prediction' in display_data.columns:
                display_data['prediction'] = display_data['prediction'].map({0: 'Non-Fraud', 1: 'Fraud'}).fillna('Unknown')

            # Format processing_time for display
            if 'processing_time' in display_data.columns:
                try:
                    display_data['processing_time'] = pd.to_datetime(display_data['processing_time'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
                except Exception:
                    pass

            st.info(f"Showing {len(display_df)} record(s). Total records in dataset: {len(df)}")

            # Create a form for each row with delete button
            st.subheader("Delete Records")
            st.markdown("Select records to delete by their ID:")

            # Multi-select for deletion
            if 'id' in display_df.columns:
                def format_id_option(id_val):
                    """Format the ID option for display"""
                    try:
                        row = display_df[display_df['id'] == id_val]
                        if len(row) > 0:
                            trans_type = row['type'].iloc[0] if 'type' in row.columns else 'N/A'
                            amount = row['amount'].iloc[0] if 'amount' in row.columns else 0
                            pred = row['prediction'].iloc[0] if 'prediction' in row.columns else 'N/A'
                            pred_label = 'Fraud' if pred == 1 else 'Non-Fraud'
                            return f"ID {id_val} - {trans_type} - ${amount:,.2f} ({pred_label})"
                        return f"ID {id_val}"
                    except Exception:
                        return f"ID {id_val}"

                ids_to_delete = st.multiselect(
                    "Select Record IDs to Delete",
                    options=display_df['id'].tolist(),
                    format_func=format_id_option,
                    help="Select one or more records to delete"
                )

                if st.button("🗑️ Delete Selected Records", type="primary", use_container_width=True):
                    if ids_to_delete:
                        delete_result = delete_rows(ids_to_delete)
                        if delete_result.get("count", 0) > 0:
                            result_source_label = "PostgreSQL" if delete_result.get("source") == "database" else "CSV fallback"
                            st.success(f"✅ Successfully deleted {delete_result['count']} record(s) from {result_source_label}!")
                            if delete_result.get("source") != "database" and delete_result.get("error"):
                                st.warning(f"PostgreSQL delete failed. Using CSV fallback. Details: {delete_result['error']}")
                            st.info("🔄 Refreshing data... Please refresh the page or click 'Refresh Data' in the sidebar.")
                            st.rerun()
                        else:
                            if delete_result.get("error"):
                                st.error(f"❌ Failed to delete records. Details: {delete_result['error']}")
                            else:
                                st.warning("⚠️ No matching records were found for the selected IDs.")
                    else:
                        st.warning("⚠️ Please select at least one record to delete.")

            # Display the data table
            st.subheader("Records Table")
            st.dataframe(display_data, use_container_width=True, hide_index=True)

            # Quick delete by ID input
            st.divider()
            st.subheader("Quick Delete by ID")
            col1, col2 = st.columns([3, 1])
            with col1:
                quick_delete_id = st.number_input(
                    "Enter ID to Delete",
                    min_value=int(display_df['id'].min()) if 'id' in display_df.columns and len(display_df) > 0 else 1,
                    max_value=int(display_df['id'].max()) if 'id' in display_df.columns and len(display_df) > 0 else 999999,
                    value=int(display_df['id'].max()) if 'id' in display_df.columns and len(display_df) > 0 else 1,
                    step=1,
                    help="Enter a specific ID to delete"
                )
            with col2:
                st.write("")  # Spacing
                st.write("")  # Spacing
                if st.button("🗑️ Delete", type="primary", use_container_width=True):
                    delete_result = delete_rows([quick_delete_id])
                    if delete_result.get("count", 0) > 0:
                        result_source_label = "PostgreSQL" if delete_result.get("source") == "database" else "CSV fallback"
                        st.success(f"✅ Successfully deleted record ID {quick_delete_id} from {result_source_label}!")
                        if delete_result.get("source") != "database" and delete_result.get("error"):
                            st.warning(f"PostgreSQL delete failed. Using CSV fallback. Details: {delete_result['error']}")
                        st.info("🔄 Refreshing data... Please refresh the page or click 'Refresh Data' in the sidebar.")
                        st.rerun()
                    else:
                        if delete_result.get("error"):
                            st.error(f"❌ Failed to delete record ID {quick_delete_id}. Details: {delete_result['error']}")
                        else:
                            st.warning(f"⚠️ Record ID {quick_delete_id} was not found.")
        else:
            st.info("No records match the selected filters.")

if __name__ == "__main__":
    main()

