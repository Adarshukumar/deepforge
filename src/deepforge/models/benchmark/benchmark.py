"""Model benchmarking. Owner: Adarsh Kumar."""
import time, torch
def benchmark_model(model, input_size=(1,3,224,224), warmup=10, runs=50, device="cpu"):
    model = model.to(device).eval(); x = torch.randn(*input_size).to(device)
    for _ in range(warmup):
        with torch.no_grad(): model(x)
    start = time.time()
    for _ in range(runs):
        with torch.no_grad(): model(x)
    elapsed = (time.time()-start)/runs
    params = sum(p.numel() for p in model.parameters())
    return {"latency_ms": elapsed*1000, "fps": 1/elapsed, "params": params, "size_mb": params*4/1024/1024}
