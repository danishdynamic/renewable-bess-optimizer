
import json
from datetime import datetime, timezone
from kafka import KafkaProducer

KAFKA_SERVER = "localhost:29092"
TOPIC = "energy.generation.raw"

producer = KafkaProducer(
    bootstrap_servers=KAFKA_SERVER,
    value_serializer=lambda value: json.dumps(value).encode("utf-8"),
    acks="all",
    retries=5
)

# Sample solar generation event
event = {
    "time": datetime.now(timezone.utc).isoformat(),
    "region": "Germany",
    "source": "solar",
    "generation_mw": 12500.5,
    "data_source": "simulation"
}

try:
    future = producer.send(TOPIC, value=event)
    metadata = future.get(timeout=10)

    print("Event successfully published!")
    print("Topic:", metadata.topic)
    print("Partition:", metadata.partition)
    print("Offset:", metadata.offset)
    print("Data:", event)

finally:
    producer.flush()
    producer.close()
