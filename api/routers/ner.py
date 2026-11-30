"""NER router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()
class NERRequest(BaseModel): text: str
@router.post("/entities")
def entities(req: NERRequest): return {"entities": [], "owner": "Adarsh Kumar"}
