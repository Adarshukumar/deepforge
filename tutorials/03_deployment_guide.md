# Tutorial 03 — Deployment. Owner: Adarsh Kumar
- Docker: docker compose up --build
- ONNX: python scripts/export_onnx.py --output model.onnx
- Quantize: python scripts/quantize.py
- Benchmark: python scripts/benchmark.py
- CLI: python -m deepforge.models.cli.main serve --port 8000
