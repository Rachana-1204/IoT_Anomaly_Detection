class HybridDDoSDetector:
    def __init__(self):
        pass

    def predict(self, features):
        """
        features = [
            packet_rate,
            byte_rate,
            flow_duration,
            connection_count,
            protocol
        ]
        """

        packet_rate, byte_rate, flow_duration, connections, protocol = features

        explanation = []

        # Rule-based + hybrid logic
        if packet_rate > 3000:
            explanation.append("High packet rate detected")

        if byte_rate > 100000:
            explanation.append("High byte rate detected")

        if connections > 50:
            explanation.append("Too many simultaneous connections")

        if flow_duration < 1:
            explanation.append("Very short flow duration")

        if len(explanation) >= 2:
            return {
                "prediction": "DDoS Attack",
                "confidence": 0.9,
                "severity": "HIGH",
                "explanation": explanation
            }

        return {
            "prediction": "Normal Traffic",
            "confidence": 0.95,
            "severity": "LOW",
            "explanation": ["Traffic pattern appears normal"]
        }
