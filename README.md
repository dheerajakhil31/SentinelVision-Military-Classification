# SentinelVision: Military Classification System

## 📌 Overview

This project focuses on **Deep Learning-based Military Object Classification** using CNN and MobileNetV2 architectures.

It classifies military-related entities such as:

* Military Vehicles
* Tanks
* Aircraft
* Weapons
* Personnel

---

## 🧠 Models Used

* Custom CNN Model
* MobileNetV2 (Transfer Learning)

---

## 📊 Results

* Achieved strong classification performance across multiple classes
* Evaluation metrics include:

  * Accuracy
  * Confusion Matrix
  * Model Comparison

---

## 📷 Sample Outputs

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

### Model Comparison

![Model Comparison](model_comparison.png)

---

## ⚙️ How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train Model

```bash
python train_classifier.py
```

### Predict Image

```bash
python predict_image.py
```

---

## 📁 Project Structure

* `train_classifier.py` → CNN training
* `train_mobilenetv2.py` → Transfer learning model
* `predict_image.py` → Inference
* `generate_publication_plots.py` → Visualization

---

## 🚫 Note

* Dataset and trained models are not included due to size constraints.
* Can be shared upon request.

---

## 👨‍💻 Author

**Dheeraj Akhil**
