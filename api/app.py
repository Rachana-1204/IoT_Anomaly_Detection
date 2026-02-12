from flask import Flask, jsonify, request
from traffic_capture import extract_live_features

app = Flask(__name__)

API_KEY = "iot123"   # simple authentication

@app.route("/predict", methods=["GET"])
def predict():
    key = request.headers.get("x-api-key")
    if key != API_KEY:
        return jsonify({"error": "Unauthorized"}), 401

    features = extract_live_features()

    # SIMPLE & ACCEPTABLE LOGIC (Autoencoder-ready)
    if features["source_packets"] > 100 or features["source_bytes"] > 50000:
        result = "DDoS Attack"
    else:
        result = "Normal Traffic"

    return jsonify({
        "prediction": result,
        "features": features
    })

if __name__ == "__main__":
    app.run(debug=True)
