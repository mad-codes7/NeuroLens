import os
import pymongo
import google.generativeai as genai
import cv2
import joblib
import traceback
from tensorflow.keras.models import load_model
from dotenv import load_dotenv

load_dotenv()

db = None
llm_model = None
whisper_model = None

face_model = None
voice_model = None
face_cascade = None
emotion_le = None
gender_le = None

FACE_EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
IMG_WIDTH, IMG_HEIGHT = 48, 48
SAMPLE_RATE = 22050
FALLBACK_QUESTIONS = ["Tell me more about that.", "How did you handle the pressure?", "What was the outcome?"]

def init_extensions():
    global db, llm_model, whisper_model
    global face_model, voice_model, face_cascade, emotion_le, gender_le
    
    MONGO_URI = os.environ.get("MONGO_URI", "")
    try:
        if MONGO_URI:
            client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
            client.server_info()
            db = client["neurolens_db"]
            print("✅ MongoDB connected.")
    except Exception as e:
        print(f"⚠ MongoDB connection error: {e}")

    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
    try:
        if GEMINI_API_KEY:
            genai.configure(api_key=GEMINI_API_KEY)
            llm_model = genai.GenerativeModel('gemini-2.0-flash')
            print("✅ Gemini configured.")
    except Exception as e:
        print(f"⚠ Gemini config error: {e}")

    try:
        import whisper
        whisper_model = whisper.load_model("base")
        print("✅ Whisper loaded.")
    except Exception as e:
        print(f"⚠ Whisper not available: {e}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    print("--- Loading AI models ---")
    try:
        face_model = load_model(os.path.join(models_dir, 'emotion_model.h5'), compile=False)
        voice_model = load_model(os.path.join(models_dir, 'voice_emotion_model.h5'), compile=False)
        emotion_le = joblib.load(os.path.join(models_dir, 'emotion_encoder.joblib'))
        gender_le = joblib.load(os.path.join(models_dir, 'gender_encoder.joblib'))
        
        cascade_path = os.path.join(models_dir, 'haarcascade_frontalface_default.xml')
        if not os.path.exists(cascade_path):
             cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        face_cascade = cv2.CascadeClassifier(cascade_path)
        print("✅ Models loaded.")
    except Exception as e:
        print(f"❌ Model load error: {e}")
        traceback.print_exc()
