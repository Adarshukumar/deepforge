"""Explain router. Owner: Adarsh Kumar."""
from fastapi import APIRouter, File, UploadFile
router = APIRouter()
@router.post("/gradcam")
async def gradcam(file: UploadFile = File(...)): return {"explanation": "Grad-CAM heatmap ready", "owner": "Adarsh Kumar"}
