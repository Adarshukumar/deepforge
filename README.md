<div align="center">

# ⚒️ DeepForge

### *Forge Intelligence. From Scratch to Production.*

[![Python](https://img.shields.io/badge/python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C32?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.33-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-24-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![License](https://img.shields.io/badge/license-MIT-yellow?style=flat-square)](LICENSE)
[![CI](https://img.shields.io/badge/CI-passing-brightgreen?style=flat-square)](.github/workflows/ci.yml)

**20+ AI Systems &nbsp;•&nbsp; 200+ Files &nbsp;•&nbsp; 2,500+ Lines &nbsp;•&nbsp; One Repository**

[Quick Start](#-quick-start) &nbsp;•&nbsp; [Systems](#-the-systems) &nbsp;•&nbsp; [Architecture](#-architecture) &nbsp;•&nbsp; [API](#-api) &nbsp;•&nbsp; [Docs](docs/)

</div>

---

## 👤 Owner

<div align="center">

| | |
|:---:|:---|
| **Project Owner** | **Adarsh Kumar** |
| **GitHub** | [github.com/Adarshukumar](https://github.com/Adarshukumar) |
| **Rights** | **All rights belong to Adarsh Kumar** |
| **License** | MIT © 2026 Adarsh Kumar |

</div>

> **DeepForge** is owned, designed, and maintained by **Adarsh Kumar**. Every file in this repository carries his ownership.

---

## 💡 What Is DeepForge?

Most AI projects use libraries as black boxes. **DeepForge does the opposite:**

1. **Builds the deep learning engine from scratch** — autograd, backprop, optimizers in pure Python
2. **Ships 20+ production AI systems** on top — vision, language, generative, RL, and more
3. **Deploys everything** — API, dashboard, Docker, Kubernetes, CI/CD

> Learn the *math*. Build the *models*. Ship the *product*. All in one repo.

---

## 🧠 The Systems

<details>
<summary><b>👁️ Vision — Classification (13 architectures)</b></summary>

| Model | Idea | Params |
|:---|:---|---:|
| ResNet 18/34/50 | Skip connections | 11M–25M |
| EfficientNet B0/B3 | MBConv + SE attention | 5M–12M |
| DenseNet-121 | Feature reuse | 8M |
| MobileNetV2 | Inverted residuals | 3.5M |
| VGG16 / AlexNet / GoogLeNet | Classic deep CNNs | 15M–140M |
| InceptionV3 / ResNeXt / ShuffleNet / SqueezeNet | Modern efficient CNNs | 5M–30M |
| ViT / Swin Transformer | Patches + self-attention | 22M–86M |

</details>

<details>
<summary><b>🎯 Detection & Segmentation</b></summary>

| Task | Models |
|:---|:---|
| Detection | YOLO, SSD, Faster R-CNN, RetinaNet, Mask R-CNN, DETR |
| Segmentation | U-Net, DeepLabV3, FCN, Panoptic Head |

</details>

<details>
<summary><b>✍️ Language — NLP & LLM</b></summary>

| Model | Task |
|:---|:---|
| BERT | Classification, NER, QA |
| GPT | Language modeling, generation |
| NER / QA / Summarizer / Translator | Token tasks, span extraction, seq2seq |
| CLIP | Image ↔ text contrastive |
| Sentiment LSTM/CNN, TextCNN | Sentiment & text classification |

</details>

<details>
<summary><b>📈 Sequences, Generative, RL & More</b></summary>

| System | Models |
|:---|:---|
| Time Series | LSTM, GRU, BiLSTM, Transformer, ARIMA, N-BEATS |
| Generative | DCGAN, WGAN, Pix2Pix, CycleGAN, StyleGAN, VAE, Diffusion (DDPM) |
| RL | DQN, PPO, A2C, SAC, TD3, DDPG |
| Recommender | Matrix Factorization, NeuralCF, WideDeep, DeepFM |
| Anomaly | Autoencoder, Isolation Forest, LSTM-AE |
| Tabular | XGBoost, LightGBM, CatBoost, Random Forest, MLP |
| Audio / Video | AudioCNN, SpeechRecognizer, VideoCNN (3D), ActionRecognizer |
| Advanced | GradCAM/SHAP/LIME, Pruning/Distillation/Quantization, QNN, FedAvg |

</details>

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[📸 Data] --> B[🧹 Pipelines]
    B --> C[⚒️ From-Scratch Core]
    C --> D[🧠 20+ Models]
    D --> E[🏋️ Training + MLOps]
    E --> F[💾 Checkpoints]
    F --> G[🔮 Inference]
    G --> H[🌐 FastAPI]
    G --> I[🎨 Dashboard]
```

| Layer | Path | Purpose |
|:---|:---|:---|
| Core | `src/deepforge/core/` | Config, device, seed, logging |
| From-Scratch | `src/deepforge/autograd/` | Autograd, MLP, optimizers, losses |
| Models | `src/deepforge/models/` | 20+ systems, 50+ architectures |
| Data | `src/deepforge/data/` | Vision, text, series, tabular, audio, video |
| Training | `src/deepforge/training/` | Trainer, EMA, DDP, schedulers |
| Evaluation | `src/deepforge/evaluation/` | Accuracy, mAP, IoU, BLEU, ROUGE |
| Inference | `src/deepforge/inference/` | Predictor, ONNX, TensorRT, quantization |
| MLOps | `src/deepforge/mlops/` | Tracker, registry, drift, A/B testing |
| API | `api/` | 17 routers, 20+ endpoints |
| Dashboard | `frontend/` | Streamlit, 20+ pages |

Full deep-dive → [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## 🚀 Quick Start

```bash
# 1. Install
pip install -r requirements.txt
pip install -e .

# 2. Learn from scratch (no GPU needed)
python examples/01_autograd_xor.py

# 3. Train a real model
python scripts/train_classification.py --config configs/resnet50.yaml

# 4. Serve + Dashboard
uvicorn api.main:app --reload --port 8000   # http://localhost:8000/docs
streamlit run frontend/dashboard.py         # http://localhost:8501

# 5. Docker (one command)
docker compose up --build
```

> **Shortcuts:** `make install` • `make train` • `make serve` • `make test` • `make docker`

---

## 🌐 API

```bash
curl -X POST http://localhost:8000/nlp/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "DeepForge is amazing!"}'
# → {"label": "positive", "confidence": 0.9}
```

Full reference → [docs/API_REFERENCE.md](docs/API_REFERENCE.md)

---

## 📚 Documentation

| Guide | Link |
|:---|:---|
| Getting Started | [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) |
| Architecture Deep-Dive | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Model Zoo | [docs/MODEL_ZOO.md](docs/MODEL_ZOO.md) |
| API Reference | [docs/API_REFERENCE.md](docs/API_REFERENCE.md) |
| Deployment | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |
| Roadmap | [docs/ROADMAP.md](docs/ROADMAP.md) |
| Usage Guide | [USAGE.md](USAGE.md) |
| Tutorials | [tutorials/](tutorials/) |

---

## 🧪 Testing

```bash
pytest tests/ -v
```

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). All contributions become part of Adarsh Kumar's project under MIT.

## 📄 License

MIT — see [LICENSE](LICENSE). Copyright © 2026 Adarsh Kumar.

---

<div align="center">

**Forged with ❤️ by [Adarsh Kumar](https://github.com/Adarshukumar)**

⭐ *Star the repo if DeepForge helped you learn deep learning from scratch!*

</div>
