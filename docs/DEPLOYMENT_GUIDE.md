# Deployment Guide — Owner: Adarsh Kumar
## Docker
docker compose up --build
## Vercel (landing page)
Deploy frontend/ as static site; API on Render/Railway.
## Kubernetes
See deployment/kubernetes/
## Production checklist
- Train model, save checkpoint
- Export ONNX, quantize
- Load test, monitor drift
