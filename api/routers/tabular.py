"""Tabular router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()
class TabularRequest(BaseModel): features: list[float]
@router.post("/predict")
def predict(req: TabularRequest): return {"prediction": 0, "owner": "Adarsh Kumar"}
