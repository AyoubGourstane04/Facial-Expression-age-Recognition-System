# Real-Time Facial Expression & Age Recognition System

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)

A real-time deep learning application capable of detecting faces, classifying emotions, and estimating age via webcam feed. This project leverages OpenCV for face detection and a custom-trained MobileNetV2/CNN architecture for efficient inference.

## Key Features

* Real-Time Processing: Instant inference on live video streams using OpenCV.
* Dual Capabilities:
    * Expression Recognition: Classifies 7 distinct emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) trained on the FER2013 dataset.
    * Age Estimation: Predicts the approximate age of the detected subject.
* Optimized Architecture: Utilizes MobileNetV2 for lightweight and fast performance suitable for edge devices.
* Robust Preprocessing: Includes grayscale conversion, normalization, and face ROI (Region of Interest) extraction.

## Tech Stack

* Core: Python 3.x
* Computer Vision: OpenCV (cv2)
* Deep Learning: TensorFlow / Keras
* Data Handling: NumPy, Pandas
* Visualization: Matplotlib

## Project Structure

```bash
facial-expression-recognition/
├── data/
│   └── fer2013.csv             # FER2013 Dataset
├── models/
│   ├── emotion_model.h5        # Trained Emotion Recognition Model
│   └── age_model.h5            # (Optional) Trained Age Estimation Model
├── src/
│   ├── train.py                # Model training script
│   ├── model.py                # CNN / MobileNetV2 architecture definition
│   ├── inference.py            # Real-time webcam inference script
│   └── utils.py                # Helper functions (preprocessing, plotting)
├── tests/
│   └── test_model.py           # Unit tests
├── requirements.txt            # Project dependencies
└── README.md
```

## Installation & Usage

1. Clone the repository:
```bash
git clone https://github.com/AyoubGourstane04/Facial-Expression-age-Recognition-System.git
cd Facial-Expression-age-Recognition-System
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run Real-Time Inference:
```bash
python src/inference.py
```

4. Train the Model (Optional):
To retrain the model on the dataset:
```bash
python src/train.py
```

## Model Architecture

The system uses a Convolutional Neural Network (CNN) approach. For the emotion recognition task, the model was trained on the FER2013 dataset (Kaggle), which consists of 48x48 pixel grayscale images of faces.

* Input: 48x48 Grayscale images.
* Backbone: MobileNetV2 (optimized for speed) / Custom CNN.
* Output: Softmax probability distribution over 7 emotion classes.

## Resources

* FER2013 Dataset (Kaggle): https://www.kaggle.com/datasets/msambare/fer2013
* TensorFlow Documentation: https://www.tensorflow.org/
* OpenCV Documentation: https://docs.opencv.org/

## License

This project is open-source and available under the MIT License.
