import argparse
import pandas as pd
import requests
import logging
import os

parser = argparse.ArgumentParser(description="Batch scoring pipeline for customer churn.")
parser.add_argument("--input", required=True, help="Path to input CSV file")
args = parser.parse_args()

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/batch_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

API_URL = "http://localhost:8000/predict"
OUTPUT_FILE = "scored_customers.csv"

print(f"Starting batch scoring for {args.input}...")
logging.info(f"Batch scoring pipeline started for {args.input}.")

try:
    df = pd.read_csv(args.input)
    total_records = len(df)
    print(f"Loaded {total_records} customer records.")

    results = []
    success_count = 0
    error_count = 0

    for idx, row in df.iterrows():
        customer_payload = row.to_dict()
        cust_id = customer_payload.get("customerID", f"ROW_{idx}")

        try:
            response = requests.post(API_URL, json={"customer": customer_payload}, timeout=5)
            if response.status_code == 200:
                res_data = response.json()
                results.append({
                    "customerID": cust_id,
                    "churn_prediction": res_data["churn_prediction"],
                    "churn_probability": res_data["churn_probability"]
                })
                success_count += 1
            else:
                logging.error(f"Failed ID {cust_id}: Status {response.status_code} - {response.text}")
                error_count += 1
        except Exception as err:
            logging.error(f"Error processing ID {cust_id}: {str(err)}")
            error_count += 1

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False)

    avg_churn_prob = results_df["churn_probability"].mean() if not results_df.empty else 0.0

    print("\n--- BATCH RUN COMPLETE ---")
    print(f"Total Requests: {total_records}")
    print(f"Failed Predictions: {error_count}")
    print(f"Average Churn Probability: {avg_churn_prob:.2%}")

    logging.info(f"Total requests: {total_records}")
    logging.info(f"Failed predictions: {error_count}")
    logging.info(f"Average churn probability: {avg_churn_prob:.4f}")

except Exception as e:
    print(f"Batch script failed: {e}")
    logging.error(f"Batch script fatal error: {e}")