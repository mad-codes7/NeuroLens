# processors.py
# Centralized processing functions used by app.py
import os
import cv2
import numpy as np
from collections import Counter
import math
import librosa
import moviepy as movie_mp
import re
import uuid
import traceback
from PIL import Image
import model_loader as ml

# Constants
FACE_EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
IMG_W, IMG_H = 48, 48
SAMPLE_RATE = 22050
FALLBACK_QUESTIONS = ["Tell me more about that.", "How did you handle the pressure?", "What was the outcome?"]

# -------------------------
# Image processing
# -------------------------
def process_image(image_path):
    try:
        frame = cv2.imread(image_path)
        if frame is None:
            return "Error reading image"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if getattr(ml, 'face_cascade', None) is None or ml.face_cascade.empty():
            return "Face detector not ready"
        faces = ml.face_cascade.detectMultiScale(gray, 1.1, 5)
        if len(faces) == 0:
            return "No Face"
        (x, y, w, h) = faces[0]
        roi = cv2.resize(gray[y:y+h, x:x+w], (IMG_W, IMG_H))
        roi = np.expand_dims(np.expand_dims(roi, -1), 0) / 255.0
        if ml.face_model is None:
            return "Model missing"
        pred = ml.face_model.predict(roi, verbose=0)
        return FACE_EMOTION_LABELS[int(np.argmax(pred))]
    except Exception as e:
        traceback.print_exc()
        return "Error"

# -------------------------
# Posture analyzer
# -------------------------
def analyze_posture(landmarks):
    try:
        # landmarks: list of normalized landmarks (MediaPipe)
        ls = landmarks[ml.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        rs = landmarks[ml.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        nose = landmarks[ml.mp_pose.PoseLandmark.NOSE.value]
        if ls.visibility < 0.6 or rs.visibility < 0.6:
            return "Undetermined"
        # Tilt check
        angle = math.degrees(math.atan2(rs.y - ls.y, rs.x - ls.x))
        if abs(angle) > 25:
            return "Leaning/Tilting"
        shoulder_width = math.hypot(rs.x - ls.x, rs.y - ls.y)
        mid_y = (ls.y + rs.y) / 2
        neck_dist = mid_y - nose.y
        if shoulder_width == 0:
            return "Undetermined"
        ratio = neck_dist / shoulder_width
        if ratio < 0.15:
            return "Slumped"
        return "Upright"
    except Exception:
        return "Undetermined"

# -------------------------
# Video processing
# -------------------------
def process_video(video_path, frames_output_path, session_id):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    frames_per_seg = int(fps * 5)
    total_emo, total_pos = Counter(), Counter()
    timeline, frame_urls = [], []
    seg_emo, seg_pos = [], []
    fc, analyzed = 0, 0
    eye_frames = 0

    # Use MediaPipe per-request for thread-safety if available
    mp = None
    pose_ctx = None
    try:
        import mediapipe as mediapipe_mod
        mp = mediapipe_mod
    except Exception:
        mp = None

    if mp and ml.mp_pose:
        pose_ctx = ml.mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)
    else:
        pose_ctx = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if fc % 15 == 0:  # analyze ~ every 0.5s
                analyzed += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Face
                if getattr(ml, 'face_cascade', None) and not ml.face_cascade.empty():
                    faces = ml.face_cascade.detectMultiScale(gray, 1.1, 5)
                else:
                    faces = []
                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    try:
                        roi = cv2.resize(gray[y:y+h, x:x+w], (IMG_W, IMG_H))
                        roi = np.expand_dims(np.expand_dims(roi, -1), 0) / 255.0
                        if ml.face_model is not None:
                            pred = ml.face_model.predict(roi, verbose=0)
                            emo = FACE_EMOTION_LABELS[int(np.argmax(pred))]
                        else:
                            emo = "Neutral"
                        total_emo[emo] += 1
                        seg_emo.append(emo)
                        eye_frames += 1
                    except Exception:
                        total_emo['No Face'] += 1
                else:
                    total_emo['No Face'] += 1

                # Posture via MediaPipe
                pos = "Undetermined"
                try:
                    if pose_ctx:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        rgb.flags.writeable = False
                        res = pose_ctx.process(rgb)
                        if res.pose_landmarks:
                            pos = analyze_posture(res.pose_landmarks.landmark)
                        if pos != "Undetermined":
                            total_pos[pos] += 1
                            seg_pos.append(pos)
                except Exception:
                    pass

                # Save an example frame occasionally
                if analyzed % 4 == 0:
                    fn = f"frame_{fc}.jpg"
                    out_path = os.path.join(frames_output_path, fn)
                    cv2.imwrite(out_path, frame)
                    frame_urls.append(f"/static/frames/{session_id}/{fn}")

            # Segment timeline boundary logic
            if fc > 0 and fc % frames_per_seg == 0:
                start = (fc - frames_per_seg) / fps
                minutes = int(start // 60)
                seconds = int(start % 60)
                time_str = f"{minutes}:{seconds:02d}"
                issues, sugg = [], ""
                if seg_emo:
                    dom = Counter(seg_emo).most_common(1)[0][0]
                    if dom in ['Angry', 'Fear', 'Disgust', 'Sad']:
                        issues.append(f"Face: {dom}")
                        sugg += "Relax face. "
                if seg_pos:
                    domp = Counter(seg_pos).most_common(1)[0][0]
                    if domp in ['Slumped', 'Leaning/Tilting']:
                        issues.append(f"Posture: {domp}")
                        sugg += "Check alignment. "
                if not issues:
                    issues.append("Good Segment")
                    sugg = "Maintained composure."
                timeline.append({'time': start, 'time_str': time_str, 'issues': issues, 'suggestion': sugg})
                seg_emo, seg_pos = [], []
            fc += 1
    finally:
        cap.release()
        if pose_ctx:
            try:
                pose_ctx.close()
            except Exception:
                pass

    def pct(c): return {k: (v / analyzed) if analyzed else 0 for k, v in c.items()}
    dom_face = total_emo.most_common(1)[0][0] if total_emo else "Neutral"
    dom_pos = total_pos.most_common(1)[0][0] if total_pos else "Upright"
    eye_score = int((eye_frames / analyzed) * 100) if analyzed else 0

    return dom_face, dom_pos, frame_urls, pct(total_emo), pct(total_pos), timeline, eye_score

# -------------------------
# Audio processing
# -------------------------
def process_audio(video_path, out_path, sid):
    clip = None
    try:
        clip = movie_mp.VideoFileClip(video_path)
        dur = clip.duration
        if not clip.audio:
            clip.close()
            return None, "No Audio", "N/A", None, dur
        fn = "ext.mp3"
        fp = os.path.join(out_path, fn)
        clip.audio.write_audiofile(fp, codec='mp3', logger=None)
        clip.close()
        url = f"/static/audio/{sid}/{fn}"
        # MFCC extraction
        y, sr = librosa.load(fp, sr=SAMPLE_RATE)
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        feat = np.expand_dims(np.expand_dims(mfccs, 1), 0)
        # Predict safely: model may return list/tuple or array
        if ml.voice_model is None:
            return url, "Unknown", "Unknown", fp, dur
        preds = ml.voice_model.predict(feat, verbose=0)
        if isinstance(preds, (list, tuple)) and len(preds) == 2:
            pem, pgen = preds
        else:
            pem = preds
            pgen = None
        emo_idx = int(np.argmax(pem, axis=1)[0])
        v_emo = ml.emotion_le.inverse_transform([emo_idx])[0].capitalize() if ml.emotion_le is not None else "Unknown"
        if pgen is not None:
            raw = float(np.squeeze(pgen))
            gender_label = 1 if raw > 0.5 else 0
            gen = ml.gender_le.inverse_transform([gender_label])[0].capitalize() if ml.gender_le is not None else "Unknown"
        else:
            gen = "Unknown"
        return url, v_emo, gen, fp, dur
    except Exception as e:
        traceback.print_exc()
        if clip:
            try:
                clip.close()
            except Exception:
                pass
        return None, "Error", "Error", None, 0

# -------------------------
# Text processing (transcribe + basic NLP + Gemini)
# -------------------------
def process_text(audio_path, duration):
    d = {'text': '', 'wpm': 0, 'fillers': 0, 'segments': []}
    if not audio_path:
        d['transcribed'] = False
        return d
    text = ""
    try:
        if ml.whisper_model is not None:
            r = ml.whisper_model.transcribe(audio_path)
            text = r.get('text', '').strip()
        else:
            text = "Simulation: I am happy. Um, I worked hard."
    except Exception:
        traceback.print_exc()
        text = ""

    if text:
        d['text'] = text
        words = text.split()
        d['wpm'] = int(len(words) / (duration / 60)) if duration > 0 else 0
        d['fillers'] = len(re.findall(r'\b(um|uh|like|you know|actually)\b', text, re.I))
        for sent in re.split(r'(?<=[.!?]) +', text):
            s = 'neutral'
            l = sent.lower()
            if any(w in l for w in ['good', 'happy', 'great']):
                s = 'positive'
            elif any(w in l for w in ['sad', 'bad', 'worried']):
                s = 'negative'
            d['segments'].append({'text': sent.strip(), 'sentiment': s})
        # Gemini analysis for content feedback (if available)
        try:
            if ml.llm_model and len(text) > 10:
                ca = analyze_gemini(text)
                if ca:
                    d['analysis'] = ca
                    if ca.get('next_question'):
                        d['next_question'] = ca.get('next_question')
        except Exception:
            pass
    return d

# -------------------------
# Gemini helper (robust JSON extraction)
# -------------------------
def analyze_gemini(txt):
    if not ml.llm_model:
        return None
    prompt = (
        f'Act as an interviewer. Evaluate the response: """{txt}""". '
        'Return ONLY a valid JSON object with keys: score (0-100), star_check ("Yes"/"No"), '
        'feedback (list of short strings), next_question (short follow-up).'
    )
    try:
        res = ml.llm_model.generate_content(prompt)
        text = getattr(res, "text", None) or str(res)
        # Extract first JSON object in the LLM response
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_text = text[start:end+1]
            import json
            try:
                return json.loads(json_text)
            except Exception:
                # Try to fix common issues using simple replacements
                cleaned = json_text.replace("'", '"')
                try:
                    return json.loads(cleaned)
                except Exception:
                    pass
    except Exception as e:
        print("Gemini analyze error:", e)
    return None

# -------------------------
# Personality / Recommendations
# -------------------------
def calculate_personality_scores(fp, pp, ve, txt):
    def n(v): return max(0.0, min(1.0, v))
    s = {'O': 0.5, 'C': 0.5, 'E': 0.5, 'A': 0.5, 'N': 0.4}
    s['E'] += (fp.get('Happy', 0) * 0.3) + (pp.get('Upright', 0) * 0.2) + (0.2 if ve == 'Happy' else 0)
    s['N'] += (fp.get('Sad', 0) + fp.get('Angry', 0)) * 0.2 + (0.2 if ve in ['Sad', 'Fearful'] else 0)
    s['A'] += (fp.get('Happy', 0) * 0.2) - (fp.get('Angry', 0) * 0.3)
    s['C'] += (pp.get('Upright', 0) * 0.3) + (fp.get('Neutral', 0) * 0.2)
    s['O'] += (fp.get('Surprise', 0) * 0.3)
    if txt and 'excited' in txt.lower():
        s['E'] += 0.1
    return {k: n(v) for k, v in s.items()}

def generate_recommendations(ocean, fp, pp, dp, ve, df, tr):
    r = []
    if pp.get('Slumped', 0) > 0.3:
        r.append("Posture: Sit up straight.")
    if df == 'Angry':
        r.append("Face: Relax brow.")
    if ve in ['Sad', 'Fearful']:
        r.append("Voice: Speak louder.")
    if tr and tr.get('wpm', 0) > 160:
        r.append("Pace: Slow down.")
    if not r:
        r.append("Great performance!")
    # dedupe and limit
    return list(dict.fromkeys(r))[:4]
