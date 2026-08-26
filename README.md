# 🌿 Plant Disease Detection using Deep Learning

A Convolutional Neural Network (CNN) that identifies plant diseases from leaf images across **38 classes** spanning 14 crop species — built with TensorFlow/Keras and trained on the Plant Disease (PlantVillage-style) dataset.


---

## 📖 Overview

Farmers and gardeners lose significant crop yield every year to diseases that, if caught early, are often manageable. This project trains a deep CNN to **automatically detect and classify plant diseases from a single leaf photo**, making early diagnosis fast and accessible.

Give it a picture of a leaf, and the model tells you:
- ✅ Whether the plant is **healthy**
- 🦠 Or which **specific disease** it's likely suffering from

## 🌾 Supported Crops & Diseases

The model classifies **38 categories** across these crops:

`Apple` · `Blueberry` · `Cherry` · `Corn (Maize)` · `Grape` · `Orange` · `Peach` · `Bell Pepper` · `Potato` · `Raspberry` · `Soybean` · `Squash` · `Strawberry` · `Tomato`

Examples of detectable conditions include Apple Scab, Black Rot, Cedar Apple Rust, Corn Common Rust, Grape Esca (Black Measles), Citrus Greening, Potato Early/Late Blight, Tomato Yellow Leaf Curl Virus, and healthy-leaf classes for every crop.

## 🧠 Model Architecture

A CNN built from scratch in Keras `Sequential` style:

- **5 convolutional blocks** with increasing filter depth (32 → 64 → 128 → 256 → 512), each using two `Conv2D` layers + `MaxPooling2D`
- **Dropout layers** (0.25, 0.4) for regularization
- A **dense head** (1500 units, ReLU) followed by a **38-way Softmax** output layer
- Optimizer: `Adam` (learning rate = 0.0001) · Loss: `categorical_crossentropy`

Input images are resized to **128×128×3**.

## 📊 Results

| Metric | Training | Validation |
|---|---|---|
| **Accuracy** | 99.40% | 97.09% |
| **Loss** | 0.018 | 0.099 |

The model was trained for **10 epochs** on ~70,000 training images and validated on ~17,500 images. Per-class precision, recall, and F1-scores (all averaging 0.95+) along with a full confusion matrix are available in the training notebook.

## 📂 Project Structure

```
├── training_model.ipynb      # End-to-end training pipeline: data loading, CNN
│                              # architecture, training, evaluation & metrics
├── _plant_disease.ipynb      # Inference notebook: load the trained model and
│                              # predict disease class on a new leaf image
└── README.md
```

> **Note:** The dataset (`Plant_Disease_Dataset/`) and the saved model (`trained_model.keras`) are not included in this repo due to size — see setup instructions below.

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <repo-name>
```

### 2. Install dependencies
```bash
pip install tensorflow numpy pandas matplotlib seaborn opencv-python scikit-learn
```

### 3. Get the dataset
Download a PlantVillage-style dataset (e.g. from [Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)) and arrange it as:
```
Plant_Disease_Dataset/
├── train/
├── valid/
└── test/
```

### 4. Train the model
Run `training_model.ipynb` end-to-end. This will train the CNN and save the trained weights as `trained_model.keras`.

### 5. Run inference
Open `_plant_disease.ipynb`, point `image_path` to any leaf image, and run all cells to get a prediction.

```python
model = tf.keras.models.load_model('trained_model.keras')
# load & preprocess your image, then:
prediction = model.predict(input_arr)
disease = class_name[np.argmax(prediction)]
```

## 🛠️ Tech Stack

- **TensorFlow / Keras** — model building & training
- **OpenCV** — image loading & preprocessing
- **NumPy / Pandas** — data handling
- **Matplotlib / Seaborn** — visualization (accuracy curves, confusion matrix)
- **scikit-learn** — classification report & confusion matrix

## 🔮 Future Improvements

- Deploy as a web app / mobile app for real-time farm use
- Add transfer learning (e.g. MobileNet, EfficientNet) to boost accuracy and shrink model size
- Expand dataset with more crop varieties and real-world (non-lab) leaf images
- Add Grad-CAM visualizations to explain model predictions

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙌 Acknowledgements

Built on the widely-used PlantVillage plant disease dataset, a staple benchmark for agricultural computer vision research.

---

⭐ If you found this project useful, consider giving it a star!
