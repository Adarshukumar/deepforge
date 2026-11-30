<div align="center">

# 🌐 DeepForge API Reference

### *20+ endpoints, one server — by Adarsh Kumar*

**Base URL:** `http://localhost:8000` &nbsp;•&nbsp; **Interactive docs:** `/docs`

</div>

---

## Health & Discovery

| Method | Endpoint | Description |
|:---|:---|:---|
| `GET` | `/` | Service info + owner |
| `GET` | `/health` | Health check |
| `GET` | `/systems` | List all 20+ systems |

## 👁️ Vision

| Method | Endpoint | Input | Output |
|:---|:---|:---|:---|
| `POST` | `/classify/image` | multipart image | Top-5 labels + confidence |
| `POST` | `/detect/image` | multipart image | Bounding boxes |
| `POST` | `/segment/image` | multipart image | Mask shape + classes |

## ✍️ Language

| Method | Endpoint | Input | Output |
|:---|:---|:---|:---|
| `POST` | `/nlp/sentiment` | `{"text": "..."}` | Label + confidence |
| `POST` | `/qa/ask` | `{"context": "...", "question": "..."}` | Answer |
| `POST` | `/ner/entities` | `{"text": "..."}` | Entities |
| `POST` | `/summarize/text` | `{"text": "..."}` | Summary |
| `POST` | `/translate/text` | `{"text": "...", "src": "en", "tgt": "hi"}` | Translation |

## 📈 Data & Intelligence

| Method | Endpoint | Input | Output |
|:---|:---|:---|:---|
| `POST` | `/forecast/series` | `{"history": [...], "steps": 5}` | Forecast values |
| `GET` | `/recommend/user/{id}` | — | Top-K recommendations |
| `POST` | `/anomaly/detect` | `{"features": [...]}` | Anomaly score |
| `POST` | `/tabular/predict` | `{"features": [...]}` | Prediction |
| `POST` | `/audio/classify` | multipart audio | Label |
| `POST` | `/video/classify` | multipart video | Label |
| `POST` | `/explain/gradcam` | multipart image | Heatmap info |
| `GET` | `/generate/status` | — | Generative systems status |

---

## Examples

```bash
# Sentiment
curl -X POST localhost:8000/nlp/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "DeepForge is amazing!"}'

# Forecast
curl -X POST localhost:8000/forecast/series \
  -H "Content-Type: application/json" \
  -d '{"history": [1,2,3,4,5,6,7,8], "steps": 3}'

# Classification
curl -X POST localhost:8000/classify/image -F "file=@photo.jpg"
```

---

<div align="center">

*API Reference by [Adarsh Kumar](https://github.com/Adarshukumar) — DeepForge*

</div>
