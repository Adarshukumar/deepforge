"""Classification router. Owner: Adarsh Kumar."""
import io
from fastapi import APIRouter, File, UploadFile
from PIL import Image
from api.schemas import PredictionResponse, PredictionItem
router = APIRouter()
@router.post("/image", response_model=PredictionResponse)
async def classify_image(file: UploadFile = File(...)):
    from deepforge.inference import Predictor
    from deepforge.models.cnn import resnet50
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    results = Predictor(resnet50(1000), checkpoint="checkpoints/best.pth").predict_image(image, 5)
    return PredictionResponse(predictions=[PredictionItem(label=r["label"], confidence=r["confidence"]) for r in results])
