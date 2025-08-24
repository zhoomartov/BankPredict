from pyexpat import features

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import joblib

bank_app = FastAPI()

model = joblib.load('model_log.pkl')
scaler = joblib.load('scaler.pkl')

class BankSchema(BaseModel):
    person_age: float
    person_income: float
    person_emp_exp: float
    person_home_ownership: str
    loan_amnt: float
    loan_int_rate: float
    credit_score:int

@bank_app.post('/predict')

async def predict(bank: BankSchema):
    person_dict = bank.dict()

    new_home_ownership = person_dict.pop('person_home_ownership')
    home_ownership1_0 = [1 if new_home_ownership == 'OWN' else 0,
                         1 if new_home_ownership == 'OTHER' else 0,
                         1 if new_home_ownership == 'RENT' else 0]

    fueteres = list(person_dict.values()) + home_ownership1_0

    scaled_data = scaler.transform([fueteres])
    pred = model.predict(scaled_data)[0]
    proba = model.predict_proba(scaled_data)[0][1]

    return {'class': bool(pred), 'percent': round(proba)}


if __name__ == '__main__':
    uvicorn.run(bank_app, host='localhost', port=8000)