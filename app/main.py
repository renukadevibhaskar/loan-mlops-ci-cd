from fastapi import FastAPI
import pickle

app = FastAPI()

model = pickle.load(open("model/model.pkl", "rb"))

@app.post("/predict")
def predict(income: int, loan_amount: int, credit_score: int,
            employment_years: int, existing_loans: int):

    features = [[income, loan_amount, credit_score,
                 employment_years, existing_loans]]

    prediction = model.predict(features)[0]

    return {
        "risk": int(prediction)
    }