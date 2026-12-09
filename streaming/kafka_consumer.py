
import json
import os
import psycopg2

from dotenv import load_dotenv
from kafka import KafkaConsumer

load_dotenv()

# Kafka configuration
consumer = KafkaConsumer(
    "energy.generation.raw",
    bootstrap_servers="localhost:29092",
    group_id="energy-generation-consumer",
    auto_offset_reset="earliest",
    enable_auto_commit=False,
    value_deserializer=lambda value: json.loads(value.decode("utf-8"))
)

# Database connection
conn = psycopg2.connect(
    host=os.getenv("DB_HOST", "localhost"),
    port=os.getenv("DB_PORT", "5432"),
    database=os.getenv("DB_NAME", "energy_db"),
    user=os.getenv("DB_USER", "energy_user"),
    password=os.getenv("DB_PASSWORD")
)

print("Kafka consumer started...")
print("Waiting for energy events...")

try:
    for message in consumer:
        event = message.value

        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO energy_generation
                    (time, region, source, generation_mw, data_source)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (time, region, source)
                    DO UPDATE SET
                        generation_mw = EXCLUDED.generation_mw,
                        data_source = EXCLUDED.data_source
                    """,
                    (
                        event["time"],
                        event["region"],
                        event["source"],
                        event["generation_mw"],
                        event.get("data_source", "unknown")
                    )
                )

            conn.commit()

            # Commit Kafka offset only after DB success
            consumer.commit()

            print("Stored successfully:", event)

        except Exception as error:
            conn.rollback()
            print("Database insertion failed:", error)

except KeyboardInterrupt:
    print("Consumer stopped.")

finally:
    consumer.close()
    conn.close()
