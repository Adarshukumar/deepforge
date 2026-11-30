"""ONNX export. Owner: Adarsh Kumar."""
import torch
def export_onnx(model, path, input_size=(1,3,224,224), dynamic_axes=True):
    model.eval(); dummy = torch.randn(*input_size)
    torch.onnx.export(model, dummy, path, input_names=["input"], output_names=["output"], dynamic_axes={"input":{0:"batch"},"output":{0:"batch"}} if dynamic_axes else None, opset_version=14)
    return path
