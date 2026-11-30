"""Advanced quantization. Owner: Adarsh Kumar."""
import torch
def quantize_static(model, calib_loader, qconfig=torch.quantization.get_default_qconfig("fbgemm")):
    model.qconfig = qconfig; model = torch.quantization.prepare(model)
    with torch.no_grad():
        for x, _ in calib_loader: model(x)
    return torch.quantization.convert(model)
