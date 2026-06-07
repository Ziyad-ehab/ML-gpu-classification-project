# 🐶 Dog Breed Classification — End-to-End Multi-Class Image Classifier

A deep learning project that identifies the breed of a dog from an image using **Transfer Learning** with **MobileNetV2** via TensorFlow Hub. Built as part of the [Kaggle Dog Breed Identification Competition](https://www.kaggle.com/c/dog-breed-identification).

---

## 📌 Project Overview

Given an image of a dog, this model predicts its breed from **120 possible classes**. The project covers the full ML pipeline: data preprocessing, model building with transfer learning, training with callbacks, evaluation, and inference on custom images.

> *"When I'm sitting at the café and I take a photo of a dog, I want to know what breed it is."*

---

## 📁 Repository Structure

```
Dog-Breed-Classification/
├── notebooks/
│   └── Dog_breed_classification.ipynb   # Main notebook (EDA → Training → Evaluation)
├── src/
│   ├── data_pipeline.py                 # Image preprocessing & batch creation
│   ├── model.py                         # Model architecture & training functions
│   └── predict.py                       # Inference on test & custom images
├── models/                              # Saved .h5 model files (not tracked in git)
├── logs/                                # TensorBoard training logs
├── results/
│   └── submission.csv                   # Kaggle submission file
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** The `data/` folder (training images, test images) is excluded from this repository due to size. See the [Data](#-data) section for download instructions.

---

## 🧠 Model Architecture

| Component | Detail |
|---|---|
| Base Model | MobileNetV2 (pre-trained on ImageNet via TensorFlow Hub) |
| Input Shape | `(224, 224, 3)` |
| Output Layer | Dense (120 units, Softmax activation) |
| Loss Function | Categorical Crossentropy |
| Optimizer | Adam |
| Metrics | Accuracy |

The model uses **feature extraction transfer learning** — the MobileNetV2 backbone is frozen and a custom classification head is trained on top.

---

## 📊 Dataset

- **Source:** [Kaggle Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification)
- **Training images:** ~10,000+
- **Test images:** ~10,000+ (unlabeled)
- **Number of classes:** 120 dog breeds
- **Each breed has at least ~100 images** (Google AutoML recommended minimum)

### Download the data

1. Go to the [Kaggle competition page](https://www.kaggle.com/c/dog-breed-identification/data)
2. Download and extract into a `data/` folder at the project root:

```
data/
├── labels.csv
├── train/        ← training images (.jpg)
├── test/         ← test images (.jpg)
└── custom/       ← optional: your own dog photos
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+
- NVIDIA GPU with CUDA (recommended) — the notebook includes GPU verification steps

### 1. Clone the repository

```bash
git clone https://github.com/Ziyad-ehab/ML-gpu-classification-project.git
cd ML-gpu-classification-project
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run the notebook

```bash
jupyter notebook notebooks/Dog_breed_classification.ipynb
```

### GPU Verification

The notebook includes a built-in GPU check at startup:

```python
print("GPU", "available ✅" if tf.config.list_physical_devices("GPU") else "not available ❌")
```

It also includes a **CPU vs GPU benchmark** to confirm TensorFlow is using your GPU for matrix operations.

### Training

The model is first trained on **1,000 images** for fast experimentation, then scaled to the **full dataset**:

```python
# Quick experiment (1,000 images)
model = train_model()

# Full training
full_model.fit(x=full_data, epochs=NUM_EPOCHS, callbacks=[tensorboard, early_stopping])
```

### Monitor Training with TensorBoard

```bash
tensorboard --logdir logs/
```

### Inference on Custom Images

Place your own dog photos in `data/custom/` then run the prediction cells in the notebook. The model outputs the predicted breed label for each image.

---

## 🔁 Pipeline Summary

```
Raw Images (.jpg)
       ↓
Preprocessing: Decode → Normalize (0–1) → Resize (224×224) → Tensor
       ↓
Batching: tf.data pipeline (batch_size=32, shuffled for training)
       ↓
Transfer Learning: MobileNetV2 backbone + Dense(120, softmax) head
       ↓
Training: EarlyStopping (patience=3) + TensorBoard logging
       ↓
Evaluation: Prediction probabilities → Top-10 confidence visualization
       ↓
Export: Kaggle submission CSV + saved .h5 model
```

---

## 📈 Results

| Training Set Size | Validation Accuracy |
|---|---|
| 1,000 images (subset) | ~Stopped early (val_accuracy plateau) |
| Full dataset (~10,000+) | Trained to convergence |

> Training stopped automatically via `EarlyStopping` when validation accuracy stopped improving (patience = 3 epochs). Early overfitting is expected and indicates the model is learning.

---

## 🛠️ Technologies

- [TensorFlow 2.x](https://www.tensorflow.org/)
- [TensorFlow Hub](https://www.tensorflow.org/hub) — MobileNetV2 pretrained backbone
- [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) — data handling
- [Matplotlib](https://matplotlib.org/) — visualization
- [scikit-learn](https://scikit-learn.org/) — train/validation split
- [Kaggle API](https://github.com/Kaggle/kaggle-api) — dataset access

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙋 Author

**Ziyad Ehab**
[GitHub](https://github.com/Ziyad-ehab)
