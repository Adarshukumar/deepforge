"""QA router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()
class QARequest(BaseModel): context: str; question: str
@router.post("/ask")
def ask(req: QARequest): return {"answer": "See trained QA model output.", "owner": "Adarsh Kumar"}
