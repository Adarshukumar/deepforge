<div align="center">

# 📖 DeepForge Usage Guide

### *Everything you can do — by Adarsh Kumar*

</div>

---

## 1. Install

```bash
pip install -r requirements.txt && pip install -e .
# or: make install
```

## 2. Learn (No GPU Needed)

```bash
python examples/01_autograd_xor.py
```

## 3. Train

```bash
python scripts/train_classification.py --config configs/resnet50.yaml
python scripts/train_nlp.py
python scripts/train_forecast.py
python scripts/train_tabular.py
# or: make train
```

## 4. Serve

```bash
uvicorn api.main:app --reload --port 8000
# or: make serve
```

## 5. Dashboard

```bash
streamlit run frontend/dashboard.py
# or: make dashboard
```

## 6. CLI

```bash
python -m deepforge.models.cli.main train --config configs/resnet50.yaml
python -m deepforge.models.cli.main serve --port 8000
python -m deepforge.models.cli.main benchmark --model resnet50
```

## 7. Optimize & Deploy

```bash
python scripts/export_onnx.py --output model.onnx
python scripts/quantize.py
python scripts/benchmark.py
docker compose up --build
# or: make docker
```

## 8. In Code

```python
from deepforge.models.cnn import resnet50
from deepforge.inference import Predictor

predictor = Predictor(resnet50(10), checkpoint="checkpoints/best.pth")
print(predictor.predict_path("image.jpg"))
```

---

<div align="center">

*Usage Guide by [Adarsh Kumar](https://github.com/Adarshukumar) — DeepForge*

</div>
