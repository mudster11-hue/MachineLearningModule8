import pandas as pd
import requests
import json
import logging
from datetime import datetime

# Setup basic logging (Milestone 3)
logging.basicConfig(
    filename="batch_scoring.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

API_URL = "http://127.0.0.1:8000/predict"

def run_batch_job(data_filepath="all_customers.csv", output_filepath="scored_customers.csv"):
    logging.info("Starting nightly batch scoring job...")
    print("Starting batch scoring...")

    # Load active customers data
    try:
        df = pd.read_csv(data_filepath)
        logging.info(f"Loaded {len(df)} customer records from {data_filepath}")
    except Exception as e:
        logging.error(f"Failed to load customer dataset: {e}")
        print(f"Error loading file: {e}")
        return

    predictions = []
    probabilities = []
    error_count = 0

    # Iterate over each customer and call the API endpoint
    for index, row in df.iterrows():
        # Convert row to dictionary format expected by API
        customer_payload = row.to_dict()

        try:
            response = requests.post(API_URL, json=customer_payload, timeout=5)
            
            if response.status_code == 200:
                result = response.json()
                predictions.append(result.get("churn_prediction"))
                probabilities.append(result.get("churn_probability"))
            else:
                logging.warning(f"Row {index}: API returned status code {response.status_code}")
                predictions.append("ERROR")
                probabilities.append(None)
                error_count += 1

        except Exception as e:
            logging.error(f"Row {index}: Failed to connect to API - {e}")
            predictions.append("ERROR")
            probabilities.append(None)
            error_count += 1

    # Attach results back to DataFrame
    df["churn_prediction"] = predictions
    df["churn_probability"] = probabilities
    df["scored_at"] = datetime.now().isoformat()

    # Save outputs
    df.to_csv(output_filepath, index=False)
    
    # Calculate monitoring stats
    valid_probs = [p for p in probabilities if p is not None]
    avg_churn_prob = sum(valid_probs) / len(valid_probs) if valid_probs else 0
    high_risk_count = sum(1 for p in predictions if p == "Yes")

    summary_msg = (
        f"Batch job complete!\n"
        f"Total Processed: {len(df)}\n"
        f"Errors: {error_count}\n"
        f"Avg Churn Probability: {avg_churn_prob:.4f}\n"
        f"High Risk (Churn = Yes): {high_risk_count}\n"
        f"Results saved to: {output_filepath}"
    )
    
    logging.info(summary_msg.replace("\n", " | "))
    print(summary_msg)

if __name__ == "__main__":
    run_batch_job()