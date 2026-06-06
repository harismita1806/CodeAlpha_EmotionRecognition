import os
import numpy as np
import librosa
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Dataset path
DATASET_PATH = "dataset"

X = []
y = []

# Emotion labels in RAVDESS
emotion_dict = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

print("Loading audio files...")

for actor in os.listdir(DATASET_PATH):

    actor_path = os.path.join(DATASET_PATH, actor)

    if os.path.isdir(actor_path):

        for file in os.listdir(actor_path):

            if file.endswith(".wav"):

                emotion = file.split("-")[2]

                if emotion in emotion_dict:

                    file_path = os.path.join(actor_path, file)

                    signal, sr = librosa.load(file_path, sr=22050)

                    mfcc = librosa.feature.mfcc(
                        y=signal,
                        sr=sr,
                        n_mfcc=40
                    )

                    feature = np.mean(mfcc.T, axis=0)

                    X.append(feature)

                    y.append(emotion_dict[emotion])

print("Dataset Loaded Successfully!")

X = np.array(X)

encoder = LabelEncoder()

y = encoder.fit_transform(y)

joblib.dump(encoder, "label_encoder.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Sequential()

model.add(Dense(128, activation="relu", input_shape=(40,)))
model.add(Dense(64, activation="relu"))
model.add(Dense(8, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training Model...")

model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32
)

model.save("model.h5")

print("Emotion Recognition Model Trained Successfully!")