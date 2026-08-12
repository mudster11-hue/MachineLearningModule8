from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load model relative to this file's location
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Customer Churn API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model file not loaded"}), 500

    try:
        data = request.get_json(force=True)
        # Handle both {"customer": {...}} wrapper and direct dict payloads
        payload = data.get("customer", data)

        # Normalize nested dictionaries if any exist in the payload
        input_df = pd.json_normalize(payload)

        # Drop ID or target columns if present
        drop_cols = ['Churn', 'Unnamed: 0', 'customerID']
        input_df = input_df.drop(columns=[c for c in drop_cols if c in input_df.columns])

        # Convert TotalCharges to numeric (handles blanks/spaces)
        if 'TotalCharges' in input_df.columns:
            input_df['TotalCharges'] = pd.to_numeric(input_df['TotalCharges'], errors='coerce').fillna(0)

        # One-hot encode categorical features
        input_encoded = pd.get_dummies(input_df, drop_first=True)

        # Reindex to match the exact feature columns the trained model expects
        if hasattr(model, "feature_names_in_"):
            input_encoded = input_encoded.reindex(columns=model.feature_names_in_, fill_value=0)

        prob = float(model.predict_proba(input_encoded)[0][1])
        prediction = "Yes" if prob >= 0.5 else "No"

        return jsonify({
            "churn_probability": round(prob, 4),
            "churn_prediction": prediction
        })

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)