<div align="center">

# 👕 FashionMNIST Classifier using PyTorch 🚀

### Deep Learning Pipeline with GPU Training, Dropout Regularization & Custom Weight Initialization

<img src="https://img.shields.io/badge/PyTorch-DeepLearning-red?style=for-the-badge&logo=pytorch">
<img src="https://img.shields.io/badge/Dataset-FashionMNIST-blue?style=for-the-badge">
<img src="https://img.shields.io/badge/GPU-CUDA-green?style=for-the-badge">
<img src="https://img.shields.io/badge/Model-MLP-orange?style=for-the-badge">

</div>

---

# 📌 Project Overview

This repository contains a complete end-to-end **FashionMNIST image classification pipeline** implemented using **PyTorch**.

The project demonstrates:

- ✅ Mini-Batch Gradient Descent
- ✅ GPU Accelerated Training (CUDA)
- ✅ Dropout Regularization
- ✅ He (Kaiming) Weight Initialization
- ✅ CrossEntropy Loss
- ✅ Adam Optimizer
- ✅ Confusion Matrix Analysis
- ✅ Training Curve Visualization
- ✅ Modular Deep Learning Pipeline

---

# 📓 Notebook

Complete experimentation and training workflow is available in:

```text
notebook/fmnist_model_full_pipeline.ipynb
```

---

# 🧠 Model Architecture

<p align="center">
  <img src="assets/model_architecture.png" width="1000">
</p>

---

# 🗂 Repository Structure

```text
.
├── assets/
│   └── model_architecture.png
│
├── data/
│   ├── fashion-mnist_train.csv
│   └── fashion-mnist_test.csv
│
├── models/
│   ├── Fashion_model.pth
│   └── Fashion_model_weights.pth
│
├── notebook/
│   └── fmnist_model_full_pipeline.ipynb
│
├── output/
│   ├── confusion_matrix.png
│   ├── training_accuracy.png
│   └── training_loss.png
│
├── src/
│   ├── dataset.py
│   ├── evaluate.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 📚 Dataset

The model is trained on the **FashionMNIST** dataset.

FashionMNIST contains:
- 28×28 grayscale clothing images
- 10 output classes
- 60,000 training samples
- 10,000 testing samples

---

# 🧹 Data Normalization

Pixel values are normalized using:

```python
x_train = x_train / 255.0
x_test = x_test / 255.0
```

This significantly improved:
- training stability
- convergence
- overall model accuracy

---

# 🧱 Network Architecture

```text
Input (784)
    ↓
Linear(784 → 128)
    ↓
ReLU
    ↓
Dropout(0.2)
    ↓
Linear(128 → 64)
    ↓
ReLU
    ↓
Dropout(0.2)
    ↓
Linear(64 → 10)
    ↓
Output Classes
```

---

# ⚡ Features Implemented

## 🔥 GPU Training

The entire training pipeline supports CUDA acceleration.

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

---

## 🧠 He Initialization

Custom weight initialization optimized for ReLU activations.

```python
nn.init.kaiming_normal_(layer.weight)
```

---

## 🎯 CrossEntropy Loss

Used for multi-class classification.

```python
criterion = nn.CrossEntropyLoss()
```

---

## 🧱 Dropout Regularization

Dropout layers added to reduce overfitting.

```python
nn.Dropout(0.2)
```

---

## 📉 Adam Optimizer + L2 Regularization

```python
torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=1e-5
)
```

---

# 📊 Training Loss Curve

<p align="center">
  <img src="output/training_loss.png" width="700">
</p>

### Observation

The training loss decreases smoothly across epochs, indicating stable convergence and effective optimization.

The model successfully learns meaningful representations from the FashionMNIST dataset without severe instability.

---

# 📈 Training Accuracy Curve

<p align="center">
  <img src="output/training accuracy.png" width="700">
</p>

### Observation

The model achieves approximately:

```text
83% - 84%
```

training accuracy using a fully connected neural network (MLP).

The accuracy curve shows consistent learning behavior and stable optimization throughout training.

---

# 🔍 Confusion Matrix

<p align="center">
  <img src="output/confusion_matrix.png" width="850">
</p>

### Key Observations

The confusion matrix shows that the model struggles particularly with visually similar clothing categories.

Examples:
- Shirt ↔ T-shirt
- Coat ↔ Pullover
- Sneaker ↔ Ankle Boot

This behavior is expected for a simple fully connected network (MLP).

---

# 🏆 Results

| Metric | Value |
|---|---|
| Training Accuracy | ~84% |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Batch Size | 100 |
| Epochs | 25 |
| Regularization | Dropout + L2 |
| Device | CUDA GPU |

---

# ⚠ Current Limitations

Although the model now trains significantly better, some limitations still remain.

### Main Limitations

- Confusion between visually similar clothing classes
- MLP architecture lacks spatial feature extraction
- Accuracy plateaus around 84%
- CNN architectures would perform significantly better

> ## 🚀 Suggestions for Improvement
>
> - Implement CNN architecture
> - Add Batch Normalization
> - Add Validation Metrics
> - Use Learning Rate Scheduling
> - Experiment with Deeper Networks
> - Apply Data Augmentation
>
> **Please go through the notebook and suggest additional improvements.**

---

# 🚀 Installation

## Clone Repository

```bash
git clone <your_repo_url>
cd <repo_name>
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🏋️ Run Training

```bash
python src/train.py
```

---

# 📥 Evaluate Model

```bash
python src/evaluate.py
```

---

# 💾 Save Model

```python
torch.save(
    model.state_dict(),
    "Fashion_model_weights.pth"
)
```

---

# 📦 Load Saved Model

```python
model.load_state_dict(
    torch.load("Fashion_model_weights.pth")
)

model.eval()
```

---

# 🧪 Tech Stack

| Technology | Usage |
|---|---|
| Python | Programming Language |
| PyTorch | Deep Learning Framework |
| CUDA | GPU Acceleration |
| NumPy | Numerical Computing |
| Matplotlib | Visualization |
| Scikit-learn | Preprocessing |
| Jupyter Notebook | Experimentation |

---

# 📚 Concepts Demonstrated

This project demonstrates practical implementation of:

- Neural Networks
- Forward Propagation
- Backpropagation
- CrossEntropy Loss
- Optimizers
- Dropout Regularization
- Weight Initialization
- GPU Training
- Confusion Matrix Analysis
- Deep Learning Pipelines

---

# 🔮 Future Improvements

- ✅ CNN Architecture
- ✅ Batch Normalization
- ✅ Early Stopping
- ✅ TensorBoard Integration
- ✅ Learning Rate Scheduler
- ✅ Hyperparameter Tuning
- ✅ Better Data Augmentation

---

# 👨‍💻 Author

## Jatin Kushwaha

Deep Learning • PyTorch • Machine Learning

---

<div align="center">

# ⭐ If you found this useful, consider starring the repository ⭐

</div>