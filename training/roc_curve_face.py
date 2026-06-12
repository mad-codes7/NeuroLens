import os
import numpy as np
import cv2
import librosa
import matplotlib.pyplot as plt
from itertools import cycle
from tensorflow.keras.models import load_model
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import joblib

# ==============================================
# CONFIG
# ==============================================
FACE_MODEL_PATH = "emotion_model.h5"
VOICE_MODEL_PATH = "voice_emotion_model.h5"
EMOTION_ENCODER = "emotion_encoder.joblib"

FACE_DATASET = "dataset/test"      
VOICE_DATASET = "ravdess_dataset"  

IMG_WIDTH, IMG_HEIGHT = 48, 48
SAMPLE_RATE = 22050

# ==============================================
# LOAD MODELS
# ==============================================
print("\nLoading models...")

face_model = load_model(FACE_MODEL_PATH, compile=False)
voice_model = load_model(VOICE_MODEL_PATH, compile=False)
emotion_le = joblib.load(EMOTION_ENCODER)

encoder_classes = list(emotion_le.classes_)
model_output_dim = face_model.output_shape[-1]

# FIX: Only keep first N classes according to model output
emotion_classes = encoder_classes[:model_output_dim]
n_classes = len(emotion_classes)

print("Model Output Classes:", n_classes)
print("Using emotion labels:", emotion_classes)

# ==============================================
# LOAD FACE DATASET
# ==============================================
print("\nLoading FACE dataset...")

X_face, y_face = [], []

for cls in emotion_classes:
    folder = os.path.join(FACE_DATASET, cls.lower())
    if not os.path.exists(folder):
        print("⚠ Missing folder:", folder)
        continue

    for img_name in os.listdir(folder):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img = cv2.imread(os.path.join(folder, img_name))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (IMG_WIDTH, IMG_HEIGHT))
        gray = gray.astype("float32") / 255.0
        gray = np.expand_dims(gray, axis=-1)

        X_face.append(gray)
        y_face.append(cls)

X_face = np.array(X_face)
y_face = np.array(y_face)

print("Loaded FACE samples:", len(X_face))

# ==============================================
# LOAD VOICE DATASET
# ==============================================
print("\nLoading VOICE dataset...")

X_voice, y_voice = [], []

# RAVDESS EMOTION MAP (1–8 → 0–7 encoder indices)
ravdess_map = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised"
}

for actor_folder in os.listdir(VOICE_DATASET):
    actor_path = os.path.join(VOICE_DATASET, actor_folder)
    if not os.path.isdir(actor_path):
        continue

    for fname in os.listdir(actor_path):
        if not fname.endswith(".wav"):
            continue

        file_path = os.path.join(actor_path, fname)

        try:
            audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
            mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
            mfcc = mfcc.reshape(40, 1)
        except:
            continue

        emotion_id = int(fname.split("-")[2])  # Ravdess format
        emotion = ravdess_map.get(emotion_id, None)

        if emotion not in emotion_classes:
            continue

        X_voice.append(mfcc)
        y_voice.append(emotion)

X_voice = np.array(X_voice)
y_voice = np.array(y_voice)

print("Loaded VOICE samples:", len(X_voice))

# ==============================================
# PREDICT
# ==============================================
print("\nRunning predictions...")

face_probs = face_model.predict(X_face, verbose=0)
voice_probs, _ = voice_model.predict(X_voice, verbose=0)

print("Predictions completed ✔")

# ==============================================
# BINARIZE LABELS
# ==============================================
y_face_bin = label_binarize(y_face, classes=emotion_classes)
y_voice_bin = label_binarize(y_voice, classes=emotion_classes)

# ==============================================
# ROC CURVE CALCULATION
# ==============================================
fpr_face, tpr_face, auc_face = {}, {}, {}
fpr_voice, tpr_voice, auc_voice = {}, {}, {}

for i, cls in enumerate(emotion_classes):
    if np.sum(y_face_bin[:, i]) == 0:
        print(f"⚠ Skipping FACE class '{cls}' (no positive samples)")
        continue

    fpr_face[i], tpr_face[i], _ = roc_curve(y_face_bin[:, i], face_probs[:, i])
    auc_face[i] = auc(fpr_face[i], tpr_face[i])

    if np.sum(y_voice_bin[:, i]) == 0:
        print(f"⚠ Skipping VOICE class '{cls}' (no positive samples)")
        continue

    fpr_voice[i], tpr_voice[i], _ = roc_curve(y_voice_bin[:, i], voice_probs[:, i])
    auc_voice[i] = auc(fpr_voice[i], tpr_voice[i])

# ==============================================
# PLOT ROC COMPARISON
# ==============================================
plt.figure(figsize=(10, 8))
colors = cycle(["red", "green", "blue", "purple", "orange", "cyan", "magenta"])

for i, color in zip(range(n_classes), colors):
    if i not in auc_face:
        continue
    plt.plot(fpr_face[i], tpr_face[i], linestyle="--", color=color,
             label=f"FACE - {emotion_classes[i]} (AUC={auc_face[i]:.2f})")

    if i not in auc_voice:
        continue
    plt.plot(fpr_voice[i], tpr_voice[i], linestyle="-", color=color,
             label=f"VOICE - {emotion_classes[i]} (AUC={auc_voice[i]:.2f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison – Face vs Voice Models")
plt.legend(fontsize=8)
plt.grid(True)

plt.savefig("combined_roc_curve.png", dpi=300)
plt.show()

print("\nROC curve saved as combined_roc_curve.png")
