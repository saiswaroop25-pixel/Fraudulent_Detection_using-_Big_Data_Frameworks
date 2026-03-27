import csv
import json
import time
from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError

# --- Kafka Configuration ---
KAFKA_BOOTSTRAP_SERVERS = 'localhost:9092'
KAFKA_TOPIC = 'training_transactions'
CSV_FILE_PATH = 'data/fraudtrain.csv'

# --- 1. Create Kafka Topic ---
try:
    admin_client = KafkaAdminClient(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        client_id='fraud_admin_train'
    )
    
    topic_list = [NewTopic(name=KAFKA_TOPIC, num_partitions=1, replication_factor=1)]
    admin_client.create_topics(new_topics=topic_list, validate_only=False)
    print(f"Topic '{KAFKA_TOPIC}' created successfully.")

except TopicAlreadyExistsError:
    print(f"Topic '{KAFKA_TOPIC}' already exists.")
except Exception as e:
    print(f"Error creating topic: {e}")
    # We can still try to proceed
    
# --- 2. Create Kafka Producer ---
producer = KafkaProducer(
    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

# --- 3. Stream Data ---
print(f"Starting to stream data from {CSV_FILE_PATH} to topic '{KAFKA_TOPIC}'...")
try:
    with open(CSV_FILE_PATH, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            # Send data to Kafka topic
            producer.send(KAFKA_TOPIC, row)
            print(f"Sent: {row['step']}")
            # Simulate real-time stream with a small delay
            time.sleep(0.001)
            
    producer.flush()
    print("Training data streaming complete.")

except FileNotFoundError:
    print(f"ERROR: File not found at {CSV_FILE_PATH}")
    print("Please make sure 'fraudtrain.csv' is in the 'data' directory.")
except Exception as e:
    print(f"An error occurred during streaming: {e}")