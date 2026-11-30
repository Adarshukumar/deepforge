<div align="center">

# 🦁 DeepForge Model Zoo

### *Every architecture in one place — by Adarsh Kumar*

</div>

---

## 👁️ Vision — Classification

| # | Model | File | Params | Best For |
|:-:|---|---|---:|:---|
| 1 | ResNet-18/34/50 | `models/cnn/resnet.py` | 11M–25M | General classification |
| 2 | EfficientNet B0/B3 | `models/cnn/efficientnet.py` | 5M–12M | Accuracy + efficiency |
| 3 | DenseNet-121 | `models/cnn/densenet.py` | 8M | Feature reuse |
| 4 | MobileNetV2 | `models/cnn/mobilenet.py` | 3.5M | Mobile / edge |
| 5 | VGG16 | `models/cnn/vgg.py` | 138M | Classic baseline |
| 6 | AlexNet | `models/cnn/alexnet.py` | 61M | Historical |
| 7 | GoogLeNet | `models/cnn/googlenet.py` | 7M | Inception blocks |
| 8 | InceptionV3 | `models/cnn/inception_v3.py` | 24M | Multi-scale |
| 9 | ResNeXt-50 | `models/cnn/resnext.py` | 25M | Grouped convs |
| 10 | ShuffleNetV2 | `models/cnn/shufflenet.py` | 2.5M | Ultra-light |
| 11 | SqueezeNet | `models/cnn/squeezenet.py` | 1.2M | Tiny models |
| 12 | ViT-Small/Base | `models/transformer/vit.py` | 22M–86M | Transformer vision |
| 13 | Swin-Tiny | `models/transformer/swin.py` | 29M | Hierarchical attention |

## 🎯 Detection

| Model | File | Approach |
|:---|:---|:---|
| YOLO | `models/detection/yolo.py` | Single-shot dense prediction |
| SSD | `models/detection/ssd.py` | Multi-scale defaults |
| Faster R-CNN | `models/detection/faster_rcnn.py` | RPN + ROI heads |
| RetinaNet | `models/detection/retinanet.py` | Focal loss |
| Mask R-CNN | `models/detection/mask_rcnn.py` | + instance masks |
| DETR | `models/transformer/detr.py` | Set prediction with Transformer |

## 🖼️ Segmentation

| Model | File | Approach |
|:---|:---|:---|
| U-Net | `models/segmentation/unet.py` | Encoder-decoder + skips |
| DeepLabV3 | `models/segmentation/deeplab.py` | ASPP multi-scale |
| FCN | `models/segmentation/fcn.py` | Fully convolutional |
| Panoptic | `models/segmentation/mask_rcnn_seg.py` | Semantic + center + offset |

## ✍️ NLP & LLM

| Model | File | Task |
|:---|:---|:---|
| BERT | `models/transformer/bert.py` | Classification, NER, QA |
| GPT | `models/transformer/gpt.py` | Generation |
| CLIP | `models/transformer/clip.py` | Image-text |
| NER | `models/nlp/ner.py` | Token classification |
| QA | `models/nlp/qa.py` | Span extraction |
| Summarizer | `models/nlp/summarizer.py` | Extractive summary |
| Translator | `models/nlp/translator.py` | Seq2seq |
| Sentiment / TextCNN | `models/nlp/` | Sentiment, classification |

## 📈 Sequences & Generative

| System | Models | File |
|:---|:---|:---|
| Time Series | LSTM, GRU, BiLSTM, Transformer, ARIMA, N-BEATS | `models/timeseries/`, `models/rnn/` |
| GAN | DCGAN, WGAN, Pix2Pix, CycleGAN, StyleGAN | `models/gan/` |
| VAE / Diffusion | VAE, DDPM | `models/vae/`, `models/diffusion/` |
| RL | DQN, PPO, A2C, SAC, TD3, DDPG | `models/rl/` |
| Recommender | MF, NeuralCF, WideDeep, DeepFM | `models/recommender/` |
| Anomaly | Autoencoder, Isolation Forest, LSTM-AE | `models/anomaly/` |
| Tabular | XGBoost, LightGBM, CatBoost, RF, MLP | `models/tabular/` |
| Audio / Video | AudioCNN, Speech, VideoCNN, Action | `models/audio/`, `models/video/` |
| Advanced | GradCAM, SHAP, LIME, Pruning, Distillation, QNN, FedAvg | `models/explainability/`, `models/optimization/`, `models/quantum/`, `models/federated/` |

---

<div align="center">

*Model Zoo by [Adarsh Kumar](https://github.com/Adarshukumar) — DeepForge*

</div>
