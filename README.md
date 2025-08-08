# Image Recognition with TensorFlow (CIFAR-10)

This project is a deep learning-based image classification system built with **TensorFlow/Keras**. 
It uses a custom convolutional neural network (CNN) model to classify images from the **CIFAR-10 dataset** into 10 categories.

> ⚠️ Training the model may take a long time and require a GPU.

---

## Features

- Classifies images into 10 CIFAR-10 categories:
  `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`
- Custom CNN architecture with data augmentation
- Saves and loads trained model from `saved_model/`
- Modular code: separate training, prediction, and utilities
- Accuracy over 80% achievable with current setup

---

## Educational Value
- How to design CNNs for image classification
- Use of TensorFlow/Keras for model building and training
- Image preprocessing, augmentation, and dataset handling
- Working with CIFAR-10
- Model saving/loading and prediction pipelines

---

## How to Use

### 1. Install Dependencies

```bash
pip install tensorflow matplotlib numpy
```

### 2. Train the Model
```
python src/train.py
```
This will train the CNN and save the model to `saved_model/model.h5`.

### 3. Predict a New Image
Add images you want the model to predict into `examples/` folder and run:
```
python src/predict.py
```

