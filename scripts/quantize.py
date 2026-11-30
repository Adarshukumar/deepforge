"""Quantize model. Owner: Adarsh Kumar."""
from deepforge.models.cnn import resnet50
from deepforge.inference import quantize_dynamic
print("Quantized:", type(quantize_dynamic(resnet50(10))))
