<div align="center">

# 🏗️ DeepForge Architecture

### *Deep-dive into every layer — by Adarsh Kumar*

</div>

---

## 1. Design Philosophy

> **Three rules:** (1) Understand before you use. (2) Every system ships with tests. (3) If it can't deploy, it isn't done.

```
Learn (autograd) → Build (models) → Train (pipelines) → Serve (API) → Monitor (MLOps)
```

---

## 2. Layer-by-Layer

### 2.1 Core (`src/deepforge/core/`)

| Module | Responsibility |
|:---|:---|
| `config.py` | YAML → typed `Config` dataclass |
| `device.py` | Auto-select CUDA / MPS / CPU |
| `seed.py` | Full reproducibility (Python, NumPy, Torch) |
| `logger.py` | Structured logging |

### 2.2 From-Scratch Engine (`src/deepforge/autograd/`)

**The `Value` graph.** Each scalar records its parents and a backward closure. `backward()` topologically sorts the DAG and applies the chain rule — reverse-mode autodiff, exactly as PyTorch does internally.

```python
a, b = Value(2.0), Value(3.0)
c = a * b + a          # c = 8, graph remembers the recipe
c.backward()           # a.grad = 4, b.grad = 2 (chain rule)
```

On top: `Neuron → Layer → MLP`, optimizers (`SGD`, `Adam`, `AdamW`), losses (MSE, cross-entropy), activations (ReLU, sigmoid, tanh, softmax).

**Proof:** the XOR test in `examples/01_autograd_xor.py` converges to loss ≈ 0.0000 with zero libraries.

### 2.3 Models (`src/deepforge/models/`)

50+ architectures across 18 domains. Each follows the same contract:

```python
model = resnet50(num_classes=10)   # or vit_small, unet, bert, dcgan, dqn...
out = model(x)                     # (B, C, H, W) -> (B, num_classes)
```

| Domain | Folder | Key idea |
|:---|:---|:---|
| CNN | `cnn/` | Skip connections, MBConv, dense blocks, inception |
| Transformer | `transformer/` | Patch embedding, multi-head attention |
| NLP | `nlp/` | Embeddings, LSTM/CNN encoders, seq2seq |
| Segmentation | `segmentation/` | Encoder-decoder + skip connections, ASPP |
| Detection | `detection/` | Dense prediction, focal loss, RPN |
| RNN / Series | `rnn/`, `timeseries/` | Gating (LSTM/GRU), AR least-squares |
| Generative | `gan/`, `vae/`, `diffusion/` | Adversarial, variational, denoising |
| RL | `rl/` | Q-learning, policy gradients, actor-critic |
| Others | `recommender/`, `anomaly/`, `tabular/`, `audio/`, `video/` | Domain-specific heads |
| Advanced | `explainability/`, `optimization/`, `quantum/`, `federated/` | GradCAM, pruning, QNN, FedAvg |

### 2.4 Data (`src/deepforge/data/`)

Unified loaders return `(train, val, test)` DataLoaders. Augmentation pipelines (light/medium/heavy), scalers, label encoders, and synthetic generators for offline development.

### 2.5 Training (`src/deepforge/training/`)

```
Trainer.fit() = train_epoch (AMP + GradScaler) → evaluate → checkpoint best → early stop
```

Plus: cosine/step/plateau schedulers, EMA weights, DDP helpers, gradient clipping, random hyperparameter search.

### 2.6 Evaluation (`src/deepforge/evaluation/`)

Classification (accuracy, F1, confusion matrix, top-k) • Segmentation (IoU, Dice) • Detection (AP, mAP) • NLP (BLEU, ROUGE-L) • Regression (MSE, MAE, RMSE, R², MAPE) • Visualization (confusion matrices, loss curves, ROC).

### 2.7 Inference (`src/deepforge/inference/`)

`Predictor` (single image) → `BatchPredictor` (throughput) → ONNX export → TensorRT → dynamic/static quantization.

### 2.8 MLOps (`src/deepforge/mlops/`)

Experiment tracker (JSON runs) • Model registry (versioned checkpoints) • Pipeline runner • Drift monitoring (PSI) • A/B testing (t-test) • Feature store.

---

## 3. Serving Topology

```mermaid
flowchart TB
    U[User] --> API[FastAPI :8000]
    U --> DASH[Streamlit :8501]
    API --> PRED[Predictor]
    PRED --> CKPT[(checkpoints/best.pth)]
    API --> ROUTERS[17 routers]
    ROUTERS --> SYS[20+ systems]
```

---

## 4. Why This Architecture Wins

| Quality | How DeepForge delivers it |
|:---|:---|
| **Learnability** | From-scratch core + tutorials + docs |
| **Breadth** | 20+ systems, 50+ architectures |
| **Depth** | Advanced training, eval, optimization, MLOps |
| **Deployability** | API, dashboard, Docker, K8s, Terraform, CI/CD |
| **Ownership** | Every file credited to Adarsh Kumar |

---

<div align="center">

*Architecture by [Adarsh Kumar](https://github.com/Adarshukumar) — DeepForge*

</div>
