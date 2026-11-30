"""NLP router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from api.schemas import TextRequest, TextResponse
router = APIRouter()
@router.post("/sentiment", response_model=TextResponse)
def sentiment(req: TextRequest):
    # Lightweight rule-based fallback (swap with trained model in production)
    positive = ["good","great","love","excellent","amazing","best"]
    score = sum(1 for w in positive if w in req.text.lower())
    label = "positive" if score > 0 else "negative"
    return TextResponse(label=label, confidence=0.9 if score>0 else 0.6)
