"""Detection router. Owner: Adarsh Kumar."""
import io
from fastapi import APIRouter, File, UploadFile
from PIL import Image
router = APIRouter()
@router.post("/image")
async def detect_image(file: UploadFile = File(...)):
    from deepforge.models.detection import YOLO
    import torch
    from torchvision import transforms
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    x = transforms.ToTensor()(image).unsqueeze(0)
    with torch.no_grad(): boxes = YOLO(20).eval()(x)
    return {"detections": YOLO(20).decode(boxes)[0], "owner": "Adarsh Kumar"}
