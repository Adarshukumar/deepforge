"""Summarize router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()
class SumRequest(BaseModel): text: str
@router.post("/text")
def summarize(req: SumRequest): return {"summary": req.text[:200], "owner": "Adarsh Kumar"}
