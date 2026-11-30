<div align="center">

# 🚀 Getting Started with DeepForge

### *From zero to your first trained model in 5 minutes — by Adarsh Kumar*

</div>

---

## Prerequisites

| Tool | Version | Check |
|:---|:---|:---|
| Python | 3.10+ | `python --version` |
| pip | latest | `pip --version` |
| Git | any | `git --version` |
| Docker *(optional)* | 24+ | `docker --version` |

> 💡 **No GPU?** No problem. The from-scratch engine and all tutorials run on CPU. GPU only speeds up large training.

---

## Step 1 — Clone & Install

```bash
git clone https://github.com/Adarshukumar/deepforge.git
cd deepforge
pip install -r requirements.txt
pip install -e .
```

> **Shortcut:** `make install`

---

## Step 2 — See the Engine Learn (30 seconds)

```bash
python examples/01_autograd_xor.py
```

```
step  20  loss=0.0344  preds=[0.2, 1.2, 1.17, -0.16]
step  60  loss=0.0002  preds=[-0.0, 1.03, 0.99, 0.0]
step 100  loss=0.0000  preds=[-0.0, 1.0, 1.0, 0.0]  ✅
```

🎉 A neural network you wrote yourself just learned XOR — no PyTorch, no libraries.

---

## Step 3 — Train a Real Model

```bash
python scripts/train_classification.py --config configs/resnet50.yaml
```

Watch it train on CIFAR-10 and save `checkpoints/best.pth`.

**Try other systems:**
```bash
python scripts/train_nlp.py          # sentiment
python scripts/train_forecast.py     # time series
python scripts/train_tabular.py      # XGBoost
python scripts/train_audio.py        # audio CNN
```

---

## Step 4 — Serve It

```bash
uvicorn api.main:app --reload --port 8000
```

| URL | What |
|:---|:---|
| http://localhost:8000/docs | Interactive API docs (Swagger) |
| http://localhost:8000/health | Health check |
| http://localhost:8000/systems | List all 20+ systems |

```bash
curl -X POST http://localhost:8000/nlp/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "DeepForge is amazing!"}'
```

---

## Step 5 — Open the Dashboard

```bash
streamlit run frontend/dashboard.py
# → http://localhost:8501
```

Upload images, analyze text, forecast series — all 20+ systems in one UI.

---

## Step 6 — Docker (Production)

```bash
docker compose up --build
# API → :8000 | Dashboard → :8501
```

---

## 🗺️ Where To Go Next

| Goal | Path |
|:---|:---|
| Understand the math | `tutorials/01_getting_started.md` → `examples/01_autograd_xor.py` |
| Train every system | `tutorials/02_training_guide.md` |
| Deploy to production | `tutorials/03_deployment_guide.md` |
| Advanced topics | `tutorials/04_advanced_topics.md` |
| Full API | [API_REFERENCE.md](API_REFERENCE.md) |
| All models | [MODEL_ZOO.md](MODEL_ZOO.md) |

---

<div align="center">

*Guide by [Adarsh Kumar](https://github.com/Adarshukumar) — DeepForge*

</div>
