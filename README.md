# 🚗 Dynamic Scene Understanding for Accident Detection & Prediction

An AI-powered traffic safety system that detects, analyzes, and predicts road accidents from dashcam videos using deep learning, computer vision, monocular depth estimation, and spatiotemporal attention mechanisms.

This project combines **YOLOv8s**, **DeepSort**, **ZoeDepth**, and a custom **Attention-Based Autoencoder** to provide:

- Unsupervised accident risk discovery
- Supervised accident prediction
- Attention-based scene understanding
- Real-time traffic analysis using only RGB dashcam footage

---

# 📌 Features

- 🚘 Real-time object detection using YOLOv8s
- 🎯 Multi-object tracking using DeepSort
- 📏 Monocular depth estimation using ZoeDepth
- 🧠 Spatiotemporal Attention Autoencoder
- 🔥 Attention heatmap visualization
- 📹 Accident prediction using ResNet + LSTM
- 📊 TensorBoard monitoring and visualization
- ⚡ Lightweight and modular architecture
- 🛣️ Works with standard dashcam footage only

---

# 🏗️ System Architecture

```text
Dashcam Video
      ↓
YOLOv8s Object Detection
      ↓
DeepSort Object Tracking
      ↓
ZoeDepth Depth Estimation
      ↓
13D Feature Vector Extraction
      ↓
Spatiotemporal Attention Autoencoder
      ↓
Risk Heatmaps + Scene Understanding
      ↓
(Optional)
ResNet + LSTM Accident Prediction
```

---

# 🧠 Technologies Used

| Technology      | Purpose                    |
| --------------- | -------------------------- |
| YOLOv8s         | Object Detection           |
| DeepSort        | Multi-object Tracking      |
| ZoeDepth        | Monocular Depth Estimation |
| PyTorch         | Deep Learning Framework    |
| OpenCV          | Video Processing           |
| ResNet18 + LSTM | Accident Prediction        |
| TensorBoard     | Training Visualization     |
| NumPy           | Numerical Computation      |

---

# 📂 Dataset

## Dashcam Accident Dataset (DAD)

The system was trained and evaluated using the **Dashcam Accident Dataset (DAD)**.

### Dataset Information

- 1730 total video clips
- 620 accident clips
- 1130 non-accident clips
- Resolution: 720p
- Real-world dashcam footage

### Accident Types

- Motorbike hits car
- Car hits car
- Motorbike hits motorbike
- Other collision scenarios

---

# ⚙️ Models

## 1. YOLOv8s — Object Detection

Detects:

- Vehicles
- Pedestrians
- Motorbikes
- Traffic participants

### Performance

| Metric    | Score |
| --------- | ----- |
| Precision | 92%   |
| Recall    | 91%   |
| mAP@50    | 96%   |
| mAP@50-95 | 71%   |

---

## 2. ZoeDepth — Depth Estimation

Generates monocular depth maps from single RGB frames without requiring stereo cameras or LiDAR.

---

## 3. Spatiotemporal Attention Autoencoder

A Transformer-inspired architecture designed for unsupervised accident risk discovery.

### Architecture Components

- MLP Encoder
- Spatial Multi-Head Attention
- Temporal Multi-Head Attention
- Positional Encoding
- GRU Layer
- Reconstruction Decoder
- Motion Prediction Head

### Input Shape

```python
(B, T, N, 13)
```

Where:

- `B` = Batch size
- `T` = Number of frames
- `N` = Number of detected objects
- `13` = Feature vector size

---

## 4. ResNet + LSTM Prediction Model

A supervised accident prediction model.

### Input

- 20-frame RGB sequence
- Shape: `[20, 3, 224, 224]`

### Performance

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 96.65% |
| Precision | 95.62% |
| Recall    | 97.25% |
| F1 Score  | 94.12% |

---

# 📊 Attention-Based Risk Discovery

The attention model identifies risky interactions such as:

- Converging vehicles
- Sudden pedestrian movement
- Crowded intersections
- Lane merging
- High-speed object interactions

Attention heatmaps are generated to visualize high-risk regions in traffic scenes.

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/your-username/accident-detection-system.git
cd accident-detection-system
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Requirements

```txt
torch
torchvision
opencv-python
numpy
ultralytics
transformers
matplotlib
tensorboard
scikit-learn
```

---

# ▶️ Running the Project

## Run Full Pipeline

```bash
python main.py
```

---

## Train Attention Autoencoder

```bash
python train_attention_model.py
```

---

## Train Prediction Model

```bash
python train_prediction_model.py
```

---

# 📈 Performance

| Module          | Runtime                |
| --------------- | ---------------------- |
| YOLOv8s         | ~25 ms/frame           |
| ZoeDepth        | ~60 ms/frame           |
| Attention Model | ~30 ms/frame           |
| Total Pipeline  | ~115 ms/frame (~9 FPS) |

---

# 🔥 Key Innovations

- Unsupervised accident risk discovery
- Spatial + temporal attention reasoning
- Explainable AI through attention heatmaps
- No need for expensive sensors
- Lightweight deployment-ready pipeline
- Modular architecture for future scalability

---

# 📊 TensorBoard

Run TensorBoard using:

```bash
tensorboard --logdir=runs
```

Used for:

- Loss visualization
- Attention heatmaps
- Embedding projections
- Accuracy tracking
- Model graph inspection

---

# 🛣️ Future Work

- Real-time optimization using TensorRT
- Long-term temporal memory
- 3D scene understanding
- Bird's Eye View (BEV) modeling
- Traffic sign and lane detection
- Edge-device deployment
- Improved night/rain robustness

---

# 👨‍💻 Authors

## Ahmed Mohamed AbdelRaouf

- Attention Autoencoder
- Spatiotemporal reasoning
- Attention visualization
- Unsupervised risk discovery

## Daniel Magdy Tadros

- DeepSort integration
- ResNet + LSTM prediction
- Dataset engineering
- Performance benchmarking

---

# 🎓 Academic Information

- Faculty of Computer Science
- October University for Modern Sciences and Arts (MSA)
- Graduation Project — 2025

---

# 📄 Citation

```bibtex
@project{dynamic_scene_understanding_2025,
  title={Dynamic Scene Understanding for Accident Detection and Prediction},
  author={Ahmed AbdelRaouf and Daniel Magdy},
  year={2025}
}
```

---

# ⭐ Acknowledgments

Special thanks to:

- YOLOv8 by Ultralytics
- ZoeDepth
- PyTorch
- Kaggle
- Dashcam Accident Dataset (DAD)

---

# 🛡️ License

This project is intended for academic and research purposes.
