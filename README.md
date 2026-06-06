# 🎤 Emotion Recognition from Speech

## 📌 Project Overview

This project recognizes human emotions from speech audio using **Deep Learning** and **MFCC (Mel-Frequency Cepstral Coefficients)** feature extraction.

The application allows users to upload a speech audio file and predicts the emotion expressed in the speech.

---

## 🚀 Features

* Upload WAV audio files
* Extract MFCC audio features
* Deep Learning based emotion classification
* Flask web interface
* Predicts emotions such as:

  * Happy
  * Sad
  * Angry
  * Neutral
  * Calm
  * Fearful
  * Disgust
  * Surprised

---

## 🛠 Technologies Used

* Python
* TensorFlow / Keras
* Flask
* Librosa
* NumPy
* Scikit-learn
* Joblib

---

## 📂 Dataset

RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

---

## ▶️ How to Run

1. Install the required libraries:

```bash
pip install -r requirements.txt
```

2. Train the model:

```bash
python train.py
```

3. Run the Flask application:

```bash
python app.py
```

4. Open your browser and visit:

```
http://127.0.0.1:5000
```

5. Upload a WAV file and predict the emotion.

---

## 📁 Project Structure

Emotion_Recognition/

* app.py
* train.py
* model.h5
* label_encoder.pkl
* requirements.txt
* README.md
* templates/
* static/
* dataset/

---

## 🎯 Output

The system predicts the emotion present in the uploaded speech audio and displays the result on the web page.

---

Developed using Python, Deep Learning, and Flask.
