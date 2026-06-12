import os
import re
import json
import random
from gtts import gTTS
import app.extensions as ext
from app.services.pdf_service import sanitize_text

def process_speech_content(path, dur, sid):
    d = {'text': '', 'wpm': 0, 'fillers': 0, 'segments': []}
    ca = {"score": 0, "feedback": ["No speech."]}
    nq = {"text": random.choice(ext.FALLBACK_QUESTIONS), "audio": ""}

    if not path:
        return d, ca, nq

    txt = ""
    if ext.whisper_model:
        try:
            txt = ext.whisper_model.transcribe(os.path.abspath(path))['text'].strip()
        except Exception as e:
            print(f"Whisper error: {e}")
            txt = ""
    else:
        txt = "Simulation transcription"

    if txt:
        d['text'] = txt
        w = txt.split()
        d['wpm'] = int(len(w)/(dur/60)) if dur > 0 else 0
        d['fillers'] = len(re.findall(r'\b(um|uh|like)\b', txt, re.I))
        for s in re.split(r'[.!?]+', txt):
            if s.strip():
                sent = 'neutral'
                if any(x in s.lower() for x in ['good','happy']): sent='positive'
                elif any(x in s.lower() for x in ['bad','sad']): sent='negative'
                d['segments'].append({'text': s.strip(), 'sentiment': sent})

        if ext.llm_model and len(txt) > 10:
            res = analyze_gemini(txt)
            if res:
                ca = res
                if res.get("next_question"): nq["text"] = res["next_question"]

        try:
            tts = gTTS(text=nq["text"], lang='en')
            fq = f"q_{sid}.mp3"
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            pq = os.path.join(base_dir, 'static', 'ai_audio', fq)
            tts.save(pq)
            nq["audio"] = f"/static/ai_audio/{fq}"
        except Exception as e:
            print(f"TTS error: {e}")

    return d, ca, nq


def analyze_gemini(txt):
    if not ext.llm_model: return None
    prompt = f"""Act as interviewer. Evaluate the following candidate response and return a JSON object with keys:
    "score" (0-100), "star_check" ("Yes" or "No"), "feedback" (array of short tips), "next_question" (a short follow-up question).
    Response: "{txt}"
    Output strictly JSON."""
    try:
        res = ext.llm_model.generate_content(prompt)
        text = res.text or ""
        first_brace = text.find('{')
        last_brace = text.rfind('}')
        if first_brace != -1 and last_brace != -1:
            json_text = text[first_brace:last_brace+1]
            return json.loads(json_text)
    except Exception as e:
        print(f"Gemini analyze error: {e}")
    return None


def calculate_personality_scores(fp, pp, ve, txt):
    def n(v): return max(0.0, min(1.0, v))
    s = {'O': 0.5, 'C': 0.5, 'E': 0.5, 'A': 0.5, 'N': 0.4}
    s['E'] += (fp.get('Happy',0)*0.3) + (pp.get('Upright',0)*0.2) + (0.2 if ve=='Happy' else 0)
    s['N'] += (fp.get('Sad',0)+fp.get('Angry',0))*0.2 + (0.2 if ve in ['Sad','Fearful'] else 0)
    s['A'] += (fp.get('Happy',0)*0.2) - (fp.get('Angry',0)*0.3)
    s['C'] += (pp.get('Upright',0)*0.3) + (fp.get('Neutral',0)*0.2)
    s['O'] += (fp.get('Surprise',0)*0.3)
    if txt and 'excited' in txt.lower(): s['E'] += 0.1
    return {k: n(v) for k,v in s.items()}


def generate_recommendations(ocean, face_pct, pos_pct, dom_posture, voice_em, dom_face, transcript):
    recs = set()

    if face_pct.get('Angry', 0) > 0.1: recs.add("Your face shows tension at times - relaxing your facial muscles can help convey confidence.")
    if face_pct.get('Sad', 0) > 0.1: recs.add("Facial expressions appear low-energy - try maintaining a positive and engaging look.")
    if face_pct.get('Fear', 0) > 0.1: recs.add("Signs of anxiety detected - taking slow breaths before answering can help regulate expressions.")
    if face_pct.get('Disgust', 0) > 0.1: recs.add("Negative microexpressions detected - keep a calm or soft-neutral expression.")
    if face_pct.get('Neutral', 0) > 0.85: recs.add("Your expression remains very neutral - using small, natural expressions can increase engagement.")

    if pos_pct.get('Slumped', 0) > 0.2: recs.add("Your posture is slouched - sit upright with shoulders aligned to project confidence.")
    if pos_pct.get('Leaning', 0) > 0.2: recs.add("Excessive leaning detected - keep your body centered in the frame.")
    if pos_pct.get('Upright', 0) > 0.7: recs.add("Great job maintaining an upright posture - this enhances your professional presence.")

    if voice_em in ["Sad", "Fearful"]: recs.add("Your voice energy is low - slightly raising your pitch and volume can help convey confidence.")
    if voice_em == "Happy": recs.add("Your vocal tone is energetic - this helps in building rapport with the interviewer.")

    if transcript:
        wpm = transcript.get('wpm', 0)
        fillers = transcript.get('fillers', 0)
        if wpm > 160: recs.add("You are speaking too fast - try pacing yourself to improve clarity.")
        if wpm < 90: recs.add("Your speech pace is too slow - consider increasing your speed slightly.")
        if fillers > 5: recs.add("Reduce filler words (um, uh, like) - pausing briefly is more professional.")
        if len(transcript.get('text', '')) < 20: recs.add("Your answers are too short - add more detail and structured explanation.")

    if ocean.get('O', 0) < 0.4: recs.add("Your responses suggest lower openness - consider offering examples showing creativity or adaptability.")
    else: recs.add("You demonstrate good openness - continue highlighting curiosity and adaptability.")
    if ocean.get('C', 0) < 0.4: recs.add("To reflect stronger conscientiousness, structure your answers more systematically.")
    else: recs.add("Strong conscientiousness detected - maintain your organized, thoughtful response style.")
    if ocean.get('E', 0) < 0.4: recs.add("Your communication appears reserved - adding enthusiasm will help convey extraversion and confidence.")
    else: recs.add("Good extraversion - your energy levels help keep the conversation engaging.")
    if ocean.get('A', 0) < 0.4: recs.add("Your tone suggests low agreeableness - show more empathy or collaborative mindset in your responses.")
    else: recs.add("Your communication reflects strong agreeableness - you come across as polite and cooperative.")
    if ocean.get('N', 0) > 0.6: recs.add("Signs of stress detected - try regulating breathing and slowing down responses.")
    else: recs.add("Low neuroticism detected - you maintain emotional stability during the interview.")

    try:
        if ext.llm_model:
            prompt = f"""
            You are an interview performance expert.
            Based on the following analysis, generate 6 advanced and personalized recommendations.
            Focus on improvement + communication + soft skills.

            Facial emotion percentages: {face_pct}
            Posture percentages: {pos_pct}
            Dominant posture: {dom_posture}
            Voice emotion: {voice_em}
            Dominant facial emotion: {dom_face}
            Transcript: "{sanitize_text(transcript.get('text',''))}"
            Personality (OCEAN): {ocean}

            Output only a JSON list of recommendations.
            """
            ai_res = ext.llm_model.generate_content(prompt)
            gen_r = json.loads(ai_res.text)
            for r in gen_r:
                recs.add(sanitize_text(r))
    except Exception as e:
        print("Gemini Rec Error:", e)

    recs_list = list(recs)
    random.shuffle(recs_list)
    return recs_list[:14]
