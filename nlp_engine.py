# nlp_engine.py
# Handles Whisper transcription and optional extra text analysis.

import traceback
try:
    import whisper
except Exception:
    whisper = None

from transformers import pipeline

whisper_model = None
sentiment_analyzer = None

def load_nlp_models():
    global whisper_model, sentiment_analyzer
    try:
        if whisper:
            whisper_model = whisper.load_model("base")
            print("✅ Whisper loaded in nlp_engine.")
    except Exception as e:
        print("Whisper load error:", e)
    try:
        sentiment_analyzer = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", return_all_scores=True)
        print("✅ Sentiment pipeline loaded.")
    except Exception as e:
        print("Sentiment pipeline error:", e)

def transcribe_audio(audio_path):
    if not whisper_model:
        return ""
    try:
        result = whisper_model.transcribe(audio_path)
        return result.get("text", "").strip()
    except Exception:
        traceback.print_exc()
        return ""

def analyze_text_personality(text):
    if not text or not sentiment_analyzer:
        return {}, {}
    results = sentiment_analyzer(text[:512])
    scores = {item['label']: item['score'] for item in results[0]}
    adjustments = {'O':0.0,'C':0.0,'E':0.0,'A':0.0,'N':0.0}
    if scores.get('joy', 0) > 0.5: adjustments['E'] += 0.1
    if scores.get('surprise', 0) > 0.3: adjustments['E'] += 0.05
    if scores.get('fear', 0) > 0.4: adjustments['N'] += 0.15
    if scores.get('sadness', 0) > 0.4: adjustments['N'] += 0.1
    if scores.get('anger', 0) > 0.4: adjustments['N'] += 0.1
    if scores.get('joy', 0) > 0.4: adjustments['A'] += 0.1
    if scores.get('anger', 0) > 0.3 or scores.get('disgust', 0) > 0.3: adjustments['A'] -= 0.15
    if scores.get('neutral', 0) > 0.5: adjustments['C'] += 0.1
    if scores.get('surprise', 0) > 0.4: adjustments['O'] += 0.1
    return adjustments, scores
