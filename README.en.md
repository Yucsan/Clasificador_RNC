# 🏖️⛰️ "Beach and Mountain" photo classifier with Transfer Learning

[Versión en español](README.md)

Binary image classification (**Mountain** vs **Beach**) with a convolutional neural network based on **Transfer Learning with MobileNetV2**, trained on a very small dataset (200 images).

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Accuracy](https://img.shields.io/badge/Val.%20accuracy-97.5%25-brightgreen)

---

## 📋 Context

The fictional travel agency **"Playa y Montaña"** (Beach and Mountain) wants to classify automatically the photos its customers send during their trips. Every photo belongs to one of two categories: **mountain** trip or **beach** trip.

| Requirement | Detail |
|---|---|
| Type of model | Convolutional neural network (CNN) |
| Dataset | 100 images per class (200 in total) |
| Minimum goal | Score ≥ **60%** |
| Deliverable | Justify the chosen technique and document the process |

**Result: 97.5% validation accuracy** (39 of 40 images), above the required 60%.

---

## 🧠 Chosen technique: Transfer Learning with MobileNetV2

### Why not train a CNN from scratch?

With only 200 images, a CNN trained from scratch has a low ceiling. I checked this experimentally (see [Improvement process](#-improvement-process)): the model stayed at around **70-75%**, with a strong bias towards the *Beach* class.

### Why Transfer Learning?

**MobileNetV2** is pretrained on **ImageNet**, so it can already extract general visual features: edges, textures, shapes and colour patterns. Instead of learning them from scratch with little data:

1. The base is **frozen** (`trainable = False`) and its knowledge is reused.
2. Only a **new classifier** (the head) is trained for this task.

**Advantages:**

- ✅ Works well with small datasets.
- ✅ Converges in very few epochs.
- ✅ Lower risk of overfitting (only the head is trained).
- ✅ Low computational cost (MobileNetV2 is a light architecture).

---

## 🏗️ Model architecture

```
Input (120×120×3)
   │
   ├─ Rescaling (1/255)
   ├─ Data Augmentation: RandomFlip · RandomZoom · RandomBrightness
   │                     RandomContrast · RandomRotation
   │
   ├─ MobileNetV2 (pretrained on ImageNet, frozen)
   │
   ├─ GlobalAveragePooling2D
   ├─ Dense(128, ReLU, he_uniform)
   ├─ Dropout(0.3)
   └─ Dense(1, sigmoid)  →  probability of "Beach"
```

| Component | Role |
|---|---|
| **Data augmentation** | Generates image variations in each epoch to improve generalisation with little data. Active only during training. |
| **Frozen MobileNetV2** | Pretrained feature extractor (~2.26 M non-trainable parameters). |
| **GlobalAveragePooling2D** | Reduces the feature maps to a vector, avoiding a huge `Flatten`. |
| **Dense + Dropout** | Light classifier; `Dropout(0.3)` reduces the risk of overfitting. |
| **Sigmoid** | Binary output: `≥ 0.5` → Beach, `< 0.5` → Mountain. |

---

## ⚙️ Pipeline

### 1. Data loading

```python
datos_train, datos_val = image_dataset_from_directory(
    './fotos',
    class_names=['Montana', 'Playa'],
    label_mode='int',
    image_size=(120, 120),
    batch_size=32,
    validation_split=0.2,
    subset='both',
    seed=24,
)
```

- **160 images** for training and **40** for validation (80/20 split).
- `seed=24` makes the split reproducible.
- Images are resized to 120×120 px.

### 2. Building the model

MobileNetV2 is loaded with `include_top=False` (without its original 1000-class classifier) and `weights='imagenet'`, then frozen. The augmentation layers and the new head are added to it.

### 3. Training

```python
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(datos_train, epochs=30, validation_data=datos_val)
```

### 4. Evaluation

*Loss* and *accuracy* curves to detect overfitting, and a confusion matrix on the validation set.

---

## 📈 Results

### Training curves

![Training curves](images/curvas_entrenamiento.png)

The model converges in very few epochs: `val_accuracy` reaches **100%** from epoch 2 and stays between 97.5% and 100%, with low `val_loss`. The final figure reported is the last epoch's: 97.5%.

### Confusion matrix (validation)

![Confusion matrix](images/matriz_confusion.png)

| Metric | Value |
|---|---|
| **Accuracy (training)** | 98.1% |
| **Accuracy (validation)** | **97.5%** (39/40 correct) |
| **Loss (validation)** | 0.0495 |
| **Mountain recall** | 94% |
| **Beach recall** | 100% |

---

## 🔄 Improvement process

The project was iterative and compared three models. The notebook keeps the final one; the first two are recorded in its conclusions.

| # | Model | Accuracy | Notes |
|---|---|---|---|
| 1 | CNN from scratch (AvgPool + SGD) | ~70% | Strong bias towards *Beach* (41% Mountain recall) |
| 2 | Adjusted CNN (MaxPool + Adam) | ~75% | Reduced bias (59% Mountain recall) |
| 3 | **Transfer Learning (MobileNetV2)** | **97.5%** | Balanced recall in both classes |

**Conclusion:** with this small dataset, using the knowledge of a pretrained model was more effective than tuning the hyperparameters of a CNN trained from scratch.

---

## ⚠️ Limitations and possible improvements

- **Small validation set (40 images):** each image is worth 2.5% of accuracy, so the metric has considerable variance. *k-fold* cross-validation would give a more reliable estimate.
- **No independent test set:** validation is used to monitor training; ideally, a separate *test set* would be reserved.
- **MobileNetV2 preprocessing:** the network expects inputs in `[-1, 1]` (`mobilenet_v2.preprocess_input`), while `Rescaling(1/255)` produces `[0, 1]`. It works, but the official preprocessing could improve the result.
- **Input size:** MobileNetV2 was trained at 224×224 (Keras warns about this with 120×120). Trying 128×128 or 224×224 could improve accuracy.
- **Fine-tuning:** unfreezing the last layers of the base with a very low learning rate is the natural next step.
- **Early stopping:** the notebook imports `EarlyStopping` but does not use it; adding it would avoid unnecessary epochs.

---

## 🚀 How to run it

The photos are not included in the repository.

```bash
# 1. Clone the repository
git clone https://github.com/Yucsan/Clasificador_RNC.git
cd Clasificador_RNC

# 2. Install the dependencies
pip install tensorflow matplotlib numpy scikit-learn jupyter

# 3. Place the images with this structure
#    fotos/
#    ├── Montana/
#    └── Playa/

# 4. Open the notebook
jupyter notebook chang_cam_fernandoyucsan_agenciaviajes.ipynb
```

---

## 🛠️ Technologies

- **Python**
- **TensorFlow / Keras**: model, data augmentation and data loading
- **MobileNetV2**: pretrained base (ImageNet)
- **scikit-learn**: confusion matrix
- **Matplotlib / NumPy**: visualisation and array handling

---

## 👤 Author

**Fernando Yucsan Chang Cam** · [GitHub](https://github.com/Yucsan)
