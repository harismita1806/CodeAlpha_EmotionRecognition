from flask import Flask, render_template, request
import librosa
import numpy as np
import joblib

from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("model.h5")
encoder = joblib.load("label_encoder.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["audio"]

    path = "temp.wav"
    file.save(path)

    signal, sr = librosa.load(path, sr=22050)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=40
    )

    feature = np.mean(mfcc.T, axis=0)

    feature = feature.reshape(1, -1)

    prediction = model.predict(feature)

    emotion = encoder.inverse_transform(
        [np.argmax(prediction)]
    )[0]

    return render_template(
        "index.html",
        prediction_text="Predicted Emotion : " + emotion.upper()
    )


if __name__ == "__main__":
    app.run(debug=True)