import random
import time

def extract_live_features():
    """
    Simulated real-time IoT traffic features
    (Used instead of packet sniffing for portability and safety)
    """
    time.sleep(1)  # simulate live delay

    return {
        "flow_duration": round(random.uniform(1, 60), 2),
        "source_packets": random.randint(1, 300),
        "destination_packets": random.randint(1, 300),
        "source_bytes": random.randint(500, 150000),
        "destination_bytes": random.randint(500, 120000)
    }
