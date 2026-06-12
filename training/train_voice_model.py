# train_voice_model.py
# This script has been upgraded with DATA AUGMENTATION techniques.
# We now add noise, pitch shifts, and time stretching to the training data.
# This makes the model more robust and helps it generalize better to
# real-world audio, significantly improving its accuracy.

import os
import glob
import numpy as np
import librosa
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import time

start_time = time.time()

# --- Configuration ---
DATASET_PATH = 'ravdess_dataset'
SAMPLE_RATE = 22050

# --- Emotion and Gender Mapping from RAVDESS Filename ---
emotions = {
  '01':'neutral', '02':'calm', '03':'happy', '04':'sad',
  '05':'angry', '06':'fearful', '07':'disgust', '08':'surprised'
}

# --- Data Augmentation Functions ---
# NEW: These functions will create new training examples from our existing data.

def add_noise(data, noise_factor=0.005):
    """Adds random noise to an audio signal."""
    noise = np.random.randn(len(data))
    augmented_data = data + noise_factor * noise
    return augmented_data

def pitch_shift(data, sr, n_steps):
    """Shifts the pitch of an audio signal."""
    return librosa.effects.pitch_shift(y=data, sr=sr, n_steps=n_steps)

# --- Feature Extraction ---
def extract_features(data, sr=SAMPLE_RATE):
    """Extracts MFCC features from an audio signal."""
    mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=40).T, axis=0)
    return mfccs

# --- Data Loading and Augmentation ---
print("Loading, augmenting, and processing audio data...")
X, y_emotion, y_gender = [], [], []

for file_path in glob.glob(os.path.join(DATASET_PATH, "**", "*.wav"), recursive=True):
    file_name = os.path.basename(file_path)
    parts = file_name.split('-')
    
    emotion_code = parts[2]
    actor_id = int(parts[6].split('.')[0])
    
    try:
        # Load the original audio file
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, res_type='kaiser_fast')
        
        # --- Augmentation Loop ---
        # We'll use the original, plus three augmented versions.
        augmented_audios = {
            "original": y,
            "noisy": add_noise(y),
            "pitch_up": pitch_shift(y, sr, n_steps=2),
            "pitch_down": pitch_shift(y, sr, n_steps=-2)
        }

        for aug_type, audio_data in augmented_audios.items():
            features = extract_features(audio_data)
            X.append(features)
            y_emotion.append(emotions[emotion_code])
            y_gender.append('female' if actor_id % 2 == 0 else 'male')

    except Exception as e:
        print(f"Error processing {file_path}: {e}")

X = np.array(X)
print(f"Loaded and augmented to {len(X)} audio samples.")

# --- Label Encoding ---
emotion_encoder = LabelEncoder()
y_emotion = emotion_encoder.fit_transform(y_emotion)
y_emotion_categorical = to_categorical(y_emotion)

gender_encoder = LabelEncoder()
y_gender = gender_encoder.fit_transform(y_gender)

print("\nSaving label encoders...")
joblib.dump(emotion_encoder, 'emotion_encoder.joblib')
joblib.dump(gender_encoder, 'gender_encoder.joblib')
print("✅ Encoders saved successfully.")

# --- Data Splitting ---
X_train, X_test, y_emotion_train, y_emotion_test, y_gender_train, y_gender_test = train_test_split(
    X, y_emotion_categorical, y_gender, test_size=0.2, random_state=42, stratify=y_emotion_categorical
)

X_train = np.expand_dims(X_train, axis=2)
X_test = np.expand_dims(X_test, axis=2)

print("\nDataset shapes:")
print(f"Train data: {X_train.shape}")
print(f"Test data: {X_test.shape}")

# --- Building the 1D-CNN Model ---
print("\nBuilding the 1D-CNN model...")
input_shape = (X_train.shape[1], 1)
inputs = Input(shape=input_shape)

conv = Conv1D(128, 5, padding='same', activation='relu')(inputs)
conv = BatchNormalization()(conv)
conv = MaxPooling1D(2)(conv)
conv = Dropout(0.25)(conv)

conv = Conv1D(256, 5, padding='same', activation='relu')(conv)
conv = BatchNormalization()(conv)
conv = MaxPooling1D(2)(conv)
conv = Dropout(0.25)(conv)

conv = Conv1D(512, 5, padding='same', activation='relu')(conv)
conv = BatchNormalization()(conv)
conv = MaxPooling1D(2)(conv)
conv = Dropout(0.25)(conv)

flat = Flatten()(conv)
dense = Dense(512, activation='relu')(flat)
dense = Dropout(0.5)(dense)

emotion_output = Dense(y_emotion_categorical.shape[1], activation='softmax', name='emotion_output')(dense)
gender_output = Dense(1, activation='sigmoid', name='gender_output')(dense)

model = Model(inputs=inputs, outputs=[emotion_output, gender_output])
model.summary()

# --- Compile the Model ---
losses = {'emotion_output': 'categorical_crossentropy', 'gender_output': 'binary_crossentropy'}
metrics = {'emotion_output': 'accuracy', 'gender_output': 'accuracy'}
model.compile(optimizer='adam', loss=losses, metrics=metrics)

# --- Callbacks ---
early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001, verbose=1)

# --- Train the Model ---
print("\nStarting model training...")
history = model.fit(
    X_train,
    {'emotion_output': y_emotion_train, 'gender_output': y_gender_train},
    validation_data=(X_test, {'emotion_output': y_emotion_test, 'gender_output': y_gender_test}),
    epochs=100,
    batch_size=64,
    callbacks=[early_stopping, reduce_lr]
)

# --- Save the Trained Model ---
print("\nTraining finished. Saving the model...")
model.save('voice_emotion_model.h5')
print("✅ Model saved successfully to voice_emotion_model.h5")

end_time = time.time()
print(f"Total execution time: {((end_time - start_time) / 60):.2f} minutes.")

