<div align="center">

# 🚢 DeepForge Deployment Guide

### *From laptop to production — by Adarsh Kumar*

</div>

---

## Option 1 — Docker (Recommended)

```bash
docker compose up --build
# API → http://localhost:8000 | Dashboard → http://localhost:8501
```

## Option 2 — Manual

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run frontend/dashboard.py --server.port 8501
```

## Option 3 — Kubernetes

```bash
kubectl apply -f deployment/kubernetes/
# Files: deployment.yaml + service.yaml (2 replicas, LoadBalancer)
```

## Option 4 — Vercel + Cloud API

| Part | Where | Why |
|:---|:---|:---|
| Landing / Dashboard | Vercel | Static + serverless friendly |
| PyTorch API | Render / Railway / Fly.io | GPU + long-running processes |

> ⚠️ PyTorch models are too heavy for Vercel serverless — keep the API on a container host.

## Option 5 — Nginx Reverse Proxy

See `deployment/nginx/nginx.conf` — routes `/` → API, `/dashboard` → Streamlit.

---

## Production Checklist

- [ ] Train model → `checkpoints/best.pth`
- [ ] Evaluate → `python scripts/evaluate.py`
- [ ] Export ONNX → `python scripts/export_onnx.py`
- [ ] Quantize → `python scripts/quantize.py`
- [ ] Benchmark → `python scripts/benchmark.py`
- [ ] Load test API (`/health`, `/systems`)
- [ ] Monitor drift (MLOps PSI) + A/B test new versions

---

<div align="center">

*Deployment Guide by [Adarsh Kumar](https://github.com/Adarshukumar) — DeepForge*

</div>
