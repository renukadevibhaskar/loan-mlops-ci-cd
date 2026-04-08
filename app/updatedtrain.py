import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# Load CSV
df = pd.read_csv(r"D:\Training_Delivery\Application_Architecture\Lab_Demos\updated-loan-mlop\app\loan_data.csv")

# Features & target
X = df[["income", "loan_amount", "credit_score", "employment_years", "existing_loans"]]
y = df["risk"]

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Save model
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained with realistic dataset!")