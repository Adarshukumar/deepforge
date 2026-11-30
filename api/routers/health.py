"""Health router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from api.schemas import HealthResponse
router = APIRouter()
@router.get("/health", response_model=HealthResponse)
def health(): return HealthResponse(status="ok", model="deepforge", owner="Adarsh Kumar")
@router.get("/systems")
def systems(): return {"systems": ["classification","detection","segmentation","nlp","timeseries","generative","rl","recommender","anomaly","tabular"], "owner": "Adarsh Kumar"}
