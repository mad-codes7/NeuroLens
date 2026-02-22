# model_loader.py
# Centralized model loading and small utility wrappers.

import os
import cv2
import joblib
import traceback

# ML imports are optional if not available in your environment
try:
    from tensorflow.keras.models import load_model
except Exception:
    load_model = None

try:
    import whisper
except Exception:
    whisper = None

try:
    import google.generativeai as genai
except Exception:
    genai = None

# Hardcoded keys (left as you requested)
GEMINI_API_KEY = "AIzaSyA7Z4SakhgJA-1pxurCQAa-EIswY-Vj3es"

# Globals
face_model = None
face_cascade = None
voice_model = None
emotion_le = None
gender_le = None
mp_pose = None
whisper_model = None
llm_model = None

def load_all_models():
    global face_model, face_cascade, voice_model, emotion_le, gender_le, mp_pose, whisper_model, llm_model
    print("--- 🧠 Loading AI Models... ---")
    # Face model + cascade
    try:
        if load_model:
            face_model = load_model('emotion_model.h5', compile=False)
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        face_cascade = cv2.CascadeClassifier(cascade_path)
        mp_pose = None
        try:
            import mediapipe as mp
            mp_pose = mp.solutions.pose
        except Exception:
            print("⚠️ MediaPipe not available.")
        print("✅ Visual models loaded (where available).")
    except Exception as e:
        print(f"❌ Error loading visual models: {e}")
        traceback.print_exc()

    # Voice model + encoders
    try:
        if load_model:
            voice_model = load_model('voice_emotion_model.h5', compile=False)
        emotion_le = joblib.load('emotion_encoder.joblib')
        gender_le = joblib.load('gender_encoder.joblib')
        print("✅ Voice models loaded (where available).")
    except Exception as e:
        print(f"❌ Error loading voice models or encoders: {e}")

    # Whisper
    try:
        if whisper:
            whisper_model = whisper.load_model("base")
            print("✅ Whisper loaded.")
    except Exception as e:
        print(f"⚠️ Whisper not loaded: {e}")

    # Gemini
    try:
        if genai:
            genai.configure(api_key=GEMINI_API_KEY)
            llm_model = genai.GenerativeModel('gemini-2.0-flash')
            print("✅ Gemini AI configured.")
    except Exception as e:
        print(f"⚠️ Gemini Error: {e}")

def are_models_loaded():
    # Minimal requirement: face and voice models and encoders exist
    # If some are missing, the app can still run in degraded mode.
    if face_model is None or voice_model is None or emotion_le is None or gender_le is None:
        return False
    if face_cascade is None:
        return False
    return True

def generate_ai_script():
    fallback = (
        "Hello, my name is John. I’m a software engineer who enjoys solving problems and building practical solutions. "
        "During my internships, I improved backend pipelines and automated manual tasks. "
        "I enjoy working with teams and appreciate constructive feedback because it helps me grow. "
        "I stay calm under pressure by organizing my tasks and focusing on one thing at a time. "
        "I believe great engineers communicate well and adapt quickly. "
        "I look forward to learning and contributing to meaningful projects."
    )
    try:
        if llm_model:
            prompt = (
                "Create a professional, first-person speaking script for mock interview practice. "
                "Length: 6–7 lines (80–120 words). "
                "Tone: confident, natural, smooth. "
                "Output only text, no quotes, no bullet points."
            )
            res = llm_model.generate_content(prompt)
            return (res.text or "").strip()
    except Exception:
        pass
    return fallback

