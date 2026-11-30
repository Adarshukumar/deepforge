"""Translate router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()
class TransRequest(BaseModel): text: str; src: str = "en"; tgt: str = "hi"
@router.post("/text")
def translate(req: TransRequest): return {"translation": req.text, "owner": "Adarsh Kumar"}
