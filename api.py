from fastapi import FastAPI
from pydantic import BaseModel
from .predict import MLService

app = FastAPI()
service = MLService()

class Ticket(BaseModel):
    subject: str = ""
    body: str

@app.post("/predict")
def predict(ticket: Ticket):
    return service.predict(ticket.subject, ticket.body)
