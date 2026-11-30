"""Segmentation router. Owner: Adarsh Kumar."""
import io
from fastapi import APIRouter, File, UploadFile
from PIL import Image
router = APIRouter()
@router.post("/image")
async def segment_image(file: UploadFile = File(...)):
    from deepforge.models.segmentation import UNet
    import torch
    from torchvision import transforms
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    x = transforms.ToTensor()(image).unsqueeze(0)
    with torch.no_grad(): mask = UNet(3, 21).eval()(x)
    return {"mask_shape": list(mask.shape), "num_classes": 21, "owner": "Adarsh Kumar"}
