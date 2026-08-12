# Customer Churn Model Deployment & Maintenance

This project deploys a Customer Churn Machine Learning model as a real-time HTTP inference API using Flask, paired with an automated batch-scoring pipeline for overnight customer risk analysis and basic execution logging.

---

## 📁 Repository Structure

```text
├── app/
│   ├── main.py              # Flask API server handling real-time prediction requests
│   └── model.pkl            # Trained scikit-learn model artifact
├── all_customers.csv        # Input dataset of active customers for batch scoring
├── batch_scoring.py         # Batch pipeline script that calls the API and logs results
├── scored_customers.csv     # Output file containing customer predictions and probabilities
├── batch_scoring.log        # Execution log tracking job runs, API errors, and metrics
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation and maintenance plan