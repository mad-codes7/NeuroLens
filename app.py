# app.py
# FINAL CLEANED + FULL FEATURED - NeuroLens
# Unified to use ReportLab for ALL PDF generation (no FPDF)

import os
from dotenv import load_dotenv
load_dotenv()
import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, request, render_template, jsonify, send_file
from tensorflow.keras.models import load_model
from collections import Counter
import uuid, mimetypes, io, json, base64, math, random, re
from datetime import datetime
import pymongo
import moviepy as movie_mp
import librosa
import joblib
from gtts import gTTS
from PIL import Image
import google.generativeai as genai
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import inch
import textwrap

# ======================================================================
# CONFIG
# ======================================================================
MONGO_URI = os.environ.get("MONGO_URI", "")
DB_NAME = "neurolens_db"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ======================================================================
# HELPERS
# ======================================================================




def sanitize_text(s):
    """Return a reasonably safe unicode string for PDF output.

    Keeps unicode but normalizes problematic punctuation and strips nulls.
    """
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)

    repl = {
        '\u2014': '-',  # em dash
        '\u2013': '-',  # en dash
        '\u2018': "'", # left single quote
        '\u2019': "'", # right single quote
        '\u201c': '"',  # left double quote
        '\u201d': '"',  # right double quote
        '\u2026': '...', # ellipsis
        '\u00a0': ' ',   # non-breaking space
    }
    for k, v in repl.items():
        s = s.replace(k, v)

    # drop control chars except newline and tab
    s = ''.join(ch for ch in s if ch == '\n' or ch == '\t' or (31 < ord(ch) < 0x10FFFF))
    return s


# small text wrapper for ReportLab canvas
def draw_wrapped_text(c, x, y, text, max_width, leading=14, font_name='Helvetica', font_size=11):
    c.setFont(font_name, font_size)
    wrapper = textwrap.TextWrapper(width=100)
    # approximate wrap by characters: refine by measuring
    lines = []
    for paragraph in str(text).split('\n'):
        paragraph = paragraph.strip()
        if not paragraph:
            lines.append('')
            continue
        # rough wrap by characters per line estimation
        approx_chars = max(40, int(max_width / (font_size * 0.6)))
        w = textwrap.fill(paragraph, width=approx_chars)
        for ln in w.split('\n'):
            lines.append(ln)

    for ln in lines:
        c.drawString(x, y, ln)
        y -= leading
    return y


# ======================================================================
# INIT: DB, Gemini, Whisper (optional)
# ======================================================================
mongo_client = None
db = None
try:
    mongo_client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    mongo_client.server_info()
    db = mongo_client[DB_NAME]
    print("✅ MongoDB connected.")
except Exception as e:
    print(f"⚠ MongoDB connection error: {e}")
    db = None

# Configure Gemini
llm_model = None
try:
    genai.configure(api_key=GEMINI_API_KEY)
    llm_model = genai.GenerativeModel('gemini-2.0-flash')
    print("✅ Gemini configured.")
except Exception as e:
    print(f"⚠ Gemini config error: {e}")
    llm_model = None

# Whisper (optional)
whisper_model = None
try:
    import whisper
    whisper_model = whisper.load_model("base")
    print("✅ Whisper loaded.")
except Exception as e:
    print(f"⚠ Whisper not available: {e}")

# ======================================================================
# APP SETUP
# ======================================================================
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# Folders
UPLOAD_FOLDER = 'static/uploads'
FRAMES_FOLDER = 'static/frames'
AUDIO_FOLDER = 'static/audio'
AI_AUDIO_FOLDER = 'static/ai_audio'
for f in [UPLOAD_FOLDER, FRAMES_FOLDER, AUDIO_FOLDER, AI_AUDIO_FOLDER]:
    os.makedirs(f, exist_ok=True)

# ======================================================================
# LOAD MODELS
# ======================================================================
print("--- Loading AI models ---")
face_model = None
voice_model = None
face_cascade = None
emotion_le = None
gender_le = None

try:
    face_model = load_model('emotion_model.h5', compile=False)
    voice_model = load_model('voice_emotion_model.h5', compile=False)
    emotion_le = joblib.load('emotion_encoder.joblib')
    gender_le = joblib.load('gender_encoder.joblib')
    face_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
    print("✅ Models loaded.")
except Exception as e:
    print(f"❌ Model load error: {e}")

# Constants
FACE_EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
IMG_WIDTH, IMG_HEIGHT = 48, 48
SAMPLE_RATE = 22050
FALLBACK_QUESTIONS = ["Tell me more about that.", "How did you handle the pressure?", "What was the outcome?"]

# ======================================================================
# ROUTES (home -> landing, /analyze -> full app)
# ======================================================================

@app.route('/download_report', methods=['POST'])
def download_report():
    try:
        data = request.get_json(silent=True)
        analysis = data.get("analysis", {})
        chart = data.get("chart_image", None)

        # Use the unified ReportLab generator
        pdf_buffer = generate_pdf_universal(
            data=analysis,
            chart_base64=chart,
            title="NeuroLens Analysis Report"
        )

        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="NeuroLens_Report.pdf"
        )

    except Exception as e:
        print("PDF ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route('/', methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/analyze', methods=['GET'])
def analyze():
    return render_template('index.html')

@app.route("/interview")
def interview_page():
    return render_template("interview.html")

@app.route("/interview/start")
def interview_start():
    q = "Tell me about yourself."

    # Generate AI voice
    audio_path = f"static/ai_audio/start_{uuid.uuid4()}.mp3"
    try:
        gTTS(q, lang="en").save(audio_path)
    except Exception:
        audio_path = ""

    return jsonify({
        "text": q,
        "audio": "/" + audio_path if audio_path else ""
    })

@app.route("/interview/answer", methods=["POST"])
def interview_answer():
    try:
        audio = request.files.get("audio")
        prev_q = request.form.get("question", "")

        if not audio:
            return jsonify({"error": "No audio received"}), 400

        # Save audio
        filename = f"static/ai_audio/{uuid.uuid4()}.webm"
        audio.save(filename)

        # ---- 1. Transcribe ----
        transcript = ""
        try:
            if whisper_model:
                transcript = whisper_model.transcribe(filename)["text"].strip()
            else:
                transcript = "Simulation transcription"
        except Exception as e:
            transcript = "Could not transcribe audio."

        # ---- 2. Gemini Evaluation ----
        prompt = f"""
        You are an interview evaluator.
        Question: {prev_q}
        Candidate Answer: {transcript}

        Evaluate the answer.
        Respond ONLY in valid JSON format:

        {{
            "score": 0-100,
            "feedback": ["one short line", "another short line"],
            "next_question": "another interview question or empty string"
        }}
        """
        try:
            resp = llm_model.generate_content(prompt) if llm_model else None
            text = (resp.text.strip() if resp and getattr(resp, 'text', None) else "")

            # Force JSON extraction
            json_text = ""
            if text:
                first = text.find('{')
                last = text.rfind('}')
                if first != -1 and last != -1:
                    json_text = text[first:last+1]

            if json_text:
                data = json.loads(json_text)
            else:
                raise ValueError("No JSON in Gemini response")

        except Exception as e:
            # fallback if Gemini returns garbage
            data = {
                "score": 60,
                "feedback": ["Good attempt.", "Be more specific in your examples."],
                "next_question": ""
            }

        next_q = data.get("next_question", "").strip()

        # ---- 3. If no next question → interview finished ----
        if next_q == "":
            return jsonify({
                "transcript": transcript,
                "score": data.get("score", 50),
                "feedback": data.get("feedback", []),
                "done": True
            })

        # ---- 4. Generate AI voice for next question ----
        audio_path = f"static/ai_audio/q_{uuid.uuid4()}.mp3"
        try:
            gTTS(next_q, lang="en").save(audio_path)
        except Exception:
            audio_path = ""  # no crash

        # ---- 5. Return next question ----
        return jsonify({
            "transcript": transcript,
            "score": data.get("score", 50),
            "feedback": data.get("feedback", []),
            "next_question": next_q,
            "next_audio": f"/{audio_path}" if audio_path else "",
            "done": False
        })

    except Exception as e:
        print("INTERVIEW ANSWER ERROR:", e)
        return jsonify({
            "error": "Processing error",
            "done": True
        })


@app.route("/interview/finish", methods=["POST"])
def interview_finish():
    try:
        data = request.get_json(silent=True)
        qa = data.get("qa", []) if data else []

        # Build a normalized payload for the universal PDF generator
        payload = {
            "face_emotion": "",
            "voice_emotion": "",
            "gender": "",
            "posture": "",
            "ocean_scores": {},
            "transcript_data": {"text": ""},
            "recommendations": []
        }

        # Create readable transcript block
        text_block = ""
        for item in qa:
            text_block += f"Q: {item.get('question','')}\n"
            text_block += f"A: {item.get('transcript','')}\n"
            text_block += f"Score: {item.get('score','')}\n"
            for fbt in item.get('feedback', []):
                text_block += f" - {fbt}\n"
            text_block += "\n"

        payload['transcript_data']['text'] = text_block

        buffer = generate_pdf_universal(payload, chart_base64=None, title="NeuroLens Interview Report")

        return send_file(
            buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name='Interview_Report.pdf'
        )

    except Exception as e:
        print("INTERVIEW FINISH PDF ERROR:", e)
        return jsonify({"error": "PDF generation failed"}), 500

@app.route("/download_interview_pdf", methods=["POST"])
def download_interview_pdf():
    try:
        data = request.get_json(silent=True)
        qa = data.get("qa", [])

        # Convert interview Q/A to standard structure
        interview_data = {
            "transcript_data": {"text": ""},
            "recommendations": [],
            "ocean_scores": {},
            "face_emotion": "",
            "voice_emotion": "",
            "gender": "",
            "posture": ""
        }

        # Build readable text block
        text_block = ""
        for item in qa:
            text_block += f"Q: {item.get('question','')}\n"
            text_block += f"A: {item.get('transcript','')}\n"
            text_block += f"Score: {item.get('score','')}\n"
            fb = item.get("feedback", [])
            for f in fb:
                text_block += f" - {f}\n"
            text_block += "\n"

        interview_data["transcript_data"]["text"] = text_block

        pdf_buffer = generate_pdf_universal(interview_data, chart_base64=None, title="NeuroLens Interview Report")

        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="Interview_Report.pdf"
        )

    except Exception as e:
        print("PDF ERROR:", e)
        return jsonify({"error": "PDF generation failed"}), 500


@app.route('/generate_script', methods=['GET'])
def generate_script():
    """
    Returns a generated 6-7 line practice script (plain text) from Gemini.
    If Gemini is unavailable, fallback to local samples.
    """
    try:
        if llm_model:
            prompt = (
                "Generate a short professional first-person interview passage suitable for reading during a practice session. "
                "Length: 6-7 short sentences (around 80-120 words). "
                "Tone: confident, natural, conversational. Output only the paragraph text."
            )
            res = llm_model.generate_content(prompt)
            text = (res.text or "").strip()
            if text:
                return jsonify({'script': text})
    except Exception as e:
        print(f"Gemini generate error: {e}")

    # Fallback options
    fallbacks = [
        "Hello, my name is [Name]. I am a software engineer with experience building scalable systems. I enjoy solving hard problems and writing clean, maintainable code. In a recent project I improved performance by optimizing database queries and caching. I collaborate closely with designers and QA to deliver reliable features. I’m excited about roles that let me learn new technologies and take ownership of critical services.",
        "My core strengths are problem solving and learning quickly. I often take complex requirements and break them down into small, testable components. During my internship I improved a data pipeline that reduced processing time by 30%. I value clear communication and focus on shipping high quality code. I enjoy mentoring peers and contributing to architecture discussions.",
        "I handle pressure by prioritizing tasks and communicating early. In a tight deadline I break work into milestones and keep stakeholders updated. I believe in iterative delivery and continuous improvement. I take ownership of my work and learn from postmortems to avoid repeating mistakes. I am eager to grow and contribute to impactful products."
    ]
    return jsonify({'script': random.choice(fallbacks)})

# ======================================================================
# PREDICT ENDPOINT (image/video)
# ======================================================================
@app.route('/predict', methods=['POST'])
def predict():
    # Minimal model ready check
    if face_model is None or voice_model is None or face_cascade is None or face_cascade.empty():
        return jsonify({'error': 'AI Models not ready.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if not file or not file.filename:
        return jsonify({'error': 'No file selected'}), 400

    session_id = str(uuid.uuid4())
    upload_dir = os.path.join(UPLOAD_FOLDER, session_id)
    os.makedirs(upload_dir, exist_ok=True)
    filename = file.filename
    file_path = os.path.join(upload_dir, filename)
    try:
        file.save(file_path)
        mime = mimetypes.guess_type(file_path)[0]
        is_video = filename.lower().endswith(('.mp4','.mov','.avi','.webm','.mkv')) or (mime and mime.startswith('video'))
        is_image = filename.lower().endswith(('.jpg','.jpeg','.png','.webp')) or (mime and mime.startswith('image'))

        resp = {}

        if is_image:
            # ---------- FACE EMOTION FROM IMAGE ----------
            face_em = process_image(file_path)

            # ---------- GENDER (optional for image) ----------
            gender = "Unknown"

            # ---------- POSTURE ESTIMATION FROM STATIC IMAGE ----------
            frame = cv2.imread(file_path)
            posture = "Undetermined"

            try:
                with mp.solutions.pose.Pose(static_image_mode=True) as pose:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = pose.process(rgb)
                    if res.pose_landmarks:
                        posture = analyze_posture(res.pose_landmarks.landmark)
            except:
                posture = "Undetermined"

            # ---------- FACE / POSTURE PERCENTAGE FOR SCORING ----------
            face_pct = {face_em: 1.0}
            pos_pct = {posture: 1.0}

            # ---------- PERSONALITY (OCEAN) FROM IMAGE ----------
            ocean = calculate_personality_scores(face_pct, pos_pct, "Neutral", "")

            # ---------- AI RECOMMENDATIONS ----------
            transcript_stub = {"wpm": 0, "fillers": 0, "text": ""}
            recs = generate_recommendations(
                ocean=ocean,
                face_pct=face_pct,
                pos_pct=pos_pct,
                dom_posture=posture,
                voice_em="Neutral",
                dom_face=face_em,
                transcript=transcript_stub
            )

            # ---------- FINAL JSON RESPONSE ----------
            resp = {
                'session_id': session_id,
                'face_emotion': face_em,
                'gender': gender,
                'posture': posture,
                'ocean_scores': ocean,
                'recommendations': recs,
                'eye_contact': 0,
                'frames': [],
                'timeline': [],
                'audio_url': None,
                'video_url': None,
                'transcript_data': {},
                'content_analysis': {},
                'next_question': None
            }

            return jsonify(resp)

        elif is_video:
            frames_dir = os.path.join(FRAMES_FOLDER, session_id); os.makedirs(frames_dir, exist_ok=True)
            audio_dir = os.path.join(AUDIO_FOLDER, session_id); os.makedirs(audio_dir, exist_ok=True)

            dom_face, dom_posture, frames, face_pct, pos_pct, timeline, eye_score = process_video_pipeline(file_path, frames_dir, session_id)
            a_url, v_emo, gen, a_path, dur = process_video_audio(file_path, audio_dir, session_id)
            transcript_data, content_analysis, next_q = process_speech_content(a_path, dur, session_id)
            ocean = calculate_personality_scores(face_pct, pos_pct, v_emo, transcript_data.get('text', ''))
            recs = generate_recommendations(ocean, face_pct, pos_pct, dom_posture, v_emo, dom_face, transcript_data)

            resp = {
                'session_id': session_id,
                'face_emotion': dom_face, 'frames': frames, 'audio_url': a_url,
                'video_url': f"/static/uploads/{session_id}/{filename}",
                'voice_emotion': v_emo, 'gender': gen, 'posture': dom_posture,
                'ocean_scores': ocean, 'recommendations': recs, 'timeline': timeline,
                'transcript_data': transcript_data, 'content_analysis': content_analysis,
                'next_question': next_q, 'eye_contact': eye_score
            }

            if db is not None:
                try:
                    rec = resp.copy()
                    rec['_id'] = session_id; rec['created_at'] = datetime.utcnow()
                    db.interview_sessions.insert_one(rec)
                except Exception as e:
                    print(f"DB save error: {e}")
        else:
            return jsonify({'error': 'Unsupported file type'}), 400

        return jsonify(resp)
    except Exception as e:
        print(f"Predict error: {e}")
        return jsonify({'error': str(e)}), 500

# ======================================================================
# UNIVERSAL PDF (ReportLab) - used by all three PDF endpoints
# ======================================================================
def generate_pdf_universal(data, chart_base64=None, title="NeuroLens Report"):
    """Create a PDF (ReportLab) and return an io.BytesIO buffer ready to send_file."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    margin_x = 50
    y = height - 50

    # TITLE
    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin_x, y, sanitize_text(title))
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(margin_x, y, "Generated on: " + datetime.now().strftime("%Y-%m-%d %H:%M"))
    y -= 30

    # Helper to add sections
    def add_section(name):
        nonlocal y
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin_x, y, sanitize_text(name))
        y -= 18
        c.setFont("Helvetica", 10)

    # SUMMARY
    add_section("Summary")
    for key in ["face_emotion", "voice_emotion", "gender", "posture"]:
        if key in data:
            line = f"{key.replace('_',' ').title()}: {data.get(key)}"
            y = draw_wrapped_text(c, margin_x, y, sanitize_text(line), max_width=width - 2 * margin_x)
            y -= 6

    y -= 8

    # OCEAN
    if "ocean_scores" in data and data.get('ocean_scores'):
        add_section("Personality (OCEAN)")
        for k, v in data['ocean_scores'].items():
            line = f"{k}: {int(v*100)}%"
            y = draw_wrapped_text(c, margin_x, y, sanitize_text(line), max_width=width - 2 * margin_x)
            y -= 4
        y -= 8

    # TRANSCRIPT
    if "transcript_data" in data and data.get('transcript_data') and data['transcript_data'].get('text'):
        td = data['transcript_data']
        add_section("Speech Analysis")
        y = draw_wrapped_text(c, margin_x, y, f"Words Per Minute: {td.get('wpm')}", max_width=width - 2 * margin_x)
        y -= 4
        y = draw_wrapped_text(c, margin_x, y, f"Filler Words: {td.get('fillers')}", max_width=width - 2 * margin_x)
        y -= 6
        # transcript block
        transcript_text = sanitize_text(td.get('text', ''))
        y = draw_wrapped_text(c, margin_x, y, "Transcript:", max_width=width - 2 * margin_x)
        y -= 6
        y = draw_wrapped_text(c, margin_x + 8, y, transcript_text, max_width=width - 2 * margin_x - 8)
        y -= 8

    # RECOMMENDATIONS
    if "recommendations" in data and data.get('recommendations'):
        add_section("Recommendations")
        for r in data['recommendations']:
            y = draw_wrapped_text(c, margin_x + 8, y, f"- {sanitize_text(r)}", max_width=width - 2 * margin_x - 8)
            y -= 4
        y -= 8

    # CHART IMAGE
    if chart_base64:
        try:
            img_bytes = base64.b64decode(chart_base64.split(',')[-1])
            img = ImageReader(io.BytesIO(img_bytes))
            # reserve space at bottom
            img_w = width - 2 * margin_x
            img_h = img_w * 0.45
            # if not enough space, create new page
            if y - img_h < 80:
                c.showPage()
                y = height - 50
            c.drawImage(img, margin_x, y - img_h, width=img_w, height=img_h, preserveAspectRatio=True)
            y -= (img_h + 10)
        except Exception as e:
            print("Chart image error:", e)
            y = draw_wrapped_text(c, margin_x, y, "Chart image unavailable.", max_width=width - 2 * margin_x)

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer

# ======================================================================
# CORE PROCESSING LOGIC (face/posture/audio/nlp)
# ======================================================================
def process_image(path):
    frame = cv2.imread(path)
    if frame is None: return "Error"
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if face_cascade.empty(): return "Error"
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0: return "No Face"
    (x,y,w,h) = faces[0]
    roi = cv2.resize(gray[y:y+h, x:x+w], (IMG_WIDTH, IMG_HEIGHT))
    roi = np.expand_dims(np.expand_dims(roi, -1), 0) / 255.0
    pred = face_model.predict(roi, verbose=0)
    return FACE_EMOTION_LABELS[int(np.argmax(pred))]

def process_video_pipeline(path, frames_dir, sid):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # Analyze one segment = 5 seconds
    frames_per_seg = int(fps * 5)

    total_emo, total_pos = Counter(), Counter()
    timeline, frame_urls = [], []
    seg_emo, seg_pos = [], []

    fc, analyzed, eye_frames = 0, 0, 0

    with mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run facial & posture analysis every 15 frames (~2 times per sec)
            if fc % 15 == 0:
                analyzed += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # ------------------ FACE EMOTION ------------------
                faces = face_cascade.detectMultiScale(gray, 1.1, 5) if not face_cascade.empty() else []
                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    try:
                        roi = cv2.resize(gray[y:y+h, x:x+w], (IMG_WIDTH, IMG_HEIGHT))
                        roi = np.expand_dims(np.expand_dims(roi, -1), 0) / 255.0
                        pred = face_model.predict(roi, verbose=0)
                        emo = FACE_EMOTION_LABELS[int(np.argmax(pred))]
                    except Exception:
                        emo = "Neutral"

                    total_emo[emo] += 1
                    seg_emo.append(emo)
                    eye_frames += 1
                else:
                    total_emo["No Face"] += 1

                # ------------------- POSTURE ----------------------
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = pose.process(rgb)

                pos = "Undetermined"
                if res.pose_landmarks:
                    try:
                        pos = analyze_posture(res.pose_landmarks.landmark)
                    except Exception:
                        pos = "Undetermined"

                if pos != "Undetermined":
                    total_pos[pos] += 1
                    seg_pos.append(pos)

                # Save frame previews every ~4 samples per segment
                if analyzed % 4 == 0:
                    fn = f"f_{fc}.jpg"
                    try:
                        cv2.imwrite(os.path.join(frames_dir, fn), frame)
                        frame_urls.append(f"/static/frames/{sid}/{fn}")
                    except Exception:
                        pass

            # --------------- TIMELINE SEGMENT EVERY 5 SECONDS -----------------
            if fc > 0 and frames_per_seg>0 and fc % frames_per_seg == 0:

                # Clean invalid entries
                emo_clean = [e for e in seg_emo if e not in ["No Face", "Undetermined"]]
                pos_clean = [p for p in seg_pos if p not in ["Undetermined"]]

                segment_feedback = []
                suggestion = ""

                # ------------------- EMOTION FEEDBACK --------------------
                if emo_clean:
                    dom_emo = Counter(emo_clean).most_common(1)[0][0]

                    if dom_emo == "Angry":
                        segment_feedback.append("Facial tension detected")
                        suggestion += "Try relaxing your facial muscles. "

                    elif dom_emo == "Fear":
                        segment_feedback.append("Anxious expression observed")
                        suggestion += "Maintain a calm, confident expression. "

                    elif dom_emo == "Sad":
                        segment_feedback.append("Low energy facial expression")
                        suggestion += "Increase enthusiasm and positivity. "

                    elif dom_emo == "Disgust":
                        segment_feedback.append("Negative reaction in facial cues")
                        suggestion += "Keep a neutral and pleasant expression. "

                    elif dom_emo == "Happy":
                        segment_feedback.append("Positive and engaging expression")
                        suggestion += "Good! Keep this energy. "

                    else:
                        segment_feedback.append(f"Neutral expression ({dom_emo})")

                # ----------------- POSTURE FEEDBACK ----------------------
                if pos_clean:
                    dom_pos = Counter(pos_clean).most_common(1)[0][0]

                    if dom_pos == "Slumped":
                        segment_feedback.append("Slouched posture detected")
                        suggestion += "Straighten your back for confidence. "

                    elif dom_pos == "Leaning":
                        segment_feedback.append("Leaning posture detected")
                        suggestion += "Align shoulders to avoid looking tense. "

                    else:
                        segment_feedback.append("Good posture maintained")

                # No signals at all
                if not emo_clean and not pos_clean:
                    segment_feedback.append("No face detected")
                    suggestion = "Ensure your face is visible to the camera."

                # ------------- TIMESTAMP for this segment -------------
                segment_start = (fc - frames_per_seg) / fps if fps else 0
                time_str = f"{int(segment_start // 60)}:{int(segment_start % 60):02d}"

                timeline.append({
                    "time": segment_start,
                    "time_str": time_str,
                    "issues": segment_feedback,
                    "suggestion": suggestion.strip() if suggestion else "Good composure"
                })

                # Reset segment arrays
                seg_emo, seg_pos = [], []

            fc += 1

    cap.release()

    # ------------------ FINAL METRICS --------------------
    eye_score = int((eye_frames / analyzed) * 100) if analyzed > 0 else 0

    def pct(counter):
        return {k: v / analyzed for k, v in counter.items()} if analyzed else {}

    dom_face = total_emo.most_common(1)[0][0] if total_emo else "Neutral"
    dom_pos = total_pos.most_common(1)[0][0] if total_pos else "Upright"

    return (
        dom_face,
        dom_pos,
        frame_urls,
        pct(total_emo),
        pct(total_pos),
        timeline,
        eye_score
    )


def analyze_posture(landmarks):
    try:
        # Relevant landmarks
        nose = landmarks[mp.solutions.pose.PoseLandmark.NOSE.value]
        ls   = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value]
        rs   = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value]
        lh   = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP.value]
        rh   = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP.value]

        # Check visibility
        if min(ls.visibility, rs.visibility, lh.visibility, rh.visibility) < 0.5:
            return "Undetermined"

        # Shoulder horizontal angle
        shoulder_angle = abs(math.degrees(math.atan2(rs.y - ls.y, rs.x - ls.x)))

        # Midpoints
        mid_shoulder_y = (ls.y + rs.y) / 2
        mid_hip_y = (lh.y + rh.y) / 2

        # Back vertical alignment (shoulders vs hips)
        back_incline = abs(math.degrees(math.atan2(mid_shoulder_y - mid_hip_y,
                                                   (ls.x + rs.x)/2 - (lh.x + rh.x)/2)))

        # Head forward tilt (nose in front of shoulders)
        forward_head = abs(nose.x - (ls.x + rs.x)/2)

        # ---- POSTURE RULES ----
        if forward_head > 0.08:
            return "Forward Head"

        if back_incline > 25:
            return "Leaning"

        # Neck compression = slumped
        if (mid_shoulder_y - nose.y) < 0.13:  # nose too close to shoulders
            return "Slumped"

        return "Upright"

    except Exception as e:
        print("Posture Error:", e)
        return "Undetermined"


def process_video_audio(vid, out, sid):
    """
    Bulletproof audio extractor + emotion classifier.
    This function WILL ALWAYS return a 5-tuple:
    (audio_url, voice_emotion, gender, audio_path, duration)
    """

    try:
        # Ensure folder exists
        os.makedirs(out, exist_ok=True)

        wav_path = os.path.join(out, "audio.wav")

        # Convert to WAV using ffmpeg
        cmd = f'ffmpeg -y -i "{vid}" -vn -ac 1 -ar 22050 "{wav_path}"'
        exit_code = os.system(cmd)

        # If ffmpeg fails → do NOT return None
        if exit_code != 0:
            print("FFMPEG ERROR: Conversion failed")
            return (None, "No Audio", "Unknown", None, 0)

        if not os.path.exists(wav_path):
            print("FFMPEG ERROR: File not created")
            return (None, "No Audio", "Unknown", None, 0)

        # Try loading WAV
        try:
            y, sr = librosa.load(wav_path, sr=SAMPLE_RATE)
        except Exception as e:
            print("LIBROSA ERROR:", e)
            return (None, "No Audio", "Unknown", wav_path, 0)

        # Empty / corrupted audio
        if y is None or len(y) == 0:
            print("AUDIO EMPTY ERROR")
            return (None, "No Audio", "Unknown", wav_path, 0)

        # Extract features
        try:
            mfccs = np.mean(
                librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0
            )
            feat = np.expand_dims(np.expand_dims(mfccs, 1), 0)
        except Exception as e:
            print("MFCC ERROR:", e)
            return (None, "Error", "Unknown", wav_path, 0)

        # Model prediction
        try:
            pem, pgen = voice_model.predict(feat, verbose=0)
            voice_em = emotion_le.inverse_transform([np.argmax(pem)])[0].capitalize()
            gender_raw = 1 if float(pgen) > 0.5 else 0
            gender = gender_le.inverse_transform([gender_raw])[0].capitalize()
        except Exception as e:
            print("VOICE MODEL ERROR:", e)
            voice_em = "Unknown"
            gender = "Unknown"

        # Duration
        try:
            duration = librosa.get_duration(y=y, sr=sr)
        except:
            duration = 0

        return (f"/static/audio/{sid}/audio.wav", voice_em, gender, wav_path, duration)

    except Exception as e:
        print("AUDIO PIPELINE FATAL ERROR:", e)
        # ALWAYS return a 5-tuple
        return (None, "Error", "Unknown", None, 0)


def process_speech_content(path, dur, sid):
    d = {'text': '', 'wpm': 0, 'fillers': 0, 'segments': []}
    ca = {"score": 0, "feedback": ["No speech."]}
    nq = {"text": random.choice(FALLBACK_QUESTIONS), "audio": ""}

    if not path:
        return d, ca, nq

    txt = ""
    if whisper_model:
        try:
            txt = whisper_model.transcribe(os.path.abspath(path))['text'].strip()
        except Exception as e:
            print(f"Whisper error: {e}")
            txt = ""
    else:
        txt = "Simulation: I am happy. Um, I worked hard."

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

        if llm_model and len(txt) > 10:
            res = analyze_gemini(txt)
            if res:
                ca = res
                if res.get("next_question"): nq["text"] = res["next_question"]

        # TTS for next question (best-effort)
        try:
            tts = gTTS(text=nq["text"], lang='en'); fq = f"q_{sid}.mp3"; pq = os.path.join(AI_AUDIO_FOLDER, fq)
            tts.save(pq); nq["audio"] = f"/static/ai_audio/{fq}"
        except Exception as e:
            print(f"TTS error: {e}")

    return d, ca, nq


def analyze_gemini(txt):
    if not llm_model: return None
    prompt = f"""Act as interviewer. Evaluate the following candidate response and return a JSON object with keys:
    "score" (0-100), "star_check" ("Yes" or "No"), "feedback" (array of short tips), "next_question" (a short follow-up question).
    Response: \"{txt}\"
    Output strictly JSON."""
    try:
        res = llm_model.generate_content(prompt)
        text = res.text or ""
        # Attempt to extract JSON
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

    # -------------------- FACE EMOTION FEEDBACK --------------------
    if face_pct.get('Angry', 0) > 0.1:
        recs.add("Your face shows tension at times - relaxing your facial muscles can help convey confidence.")

    if face_pct.get('Sad', 0) > 0.1:
        recs.add("Facial expressions appear low-energy - try maintaining a positive and engaging look.")

    if face_pct.get('Fear', 0) > 0.1:
        recs.add("Signs of anxiety detected - taking slow breaths before answering can help regulate expressions.")

    if face_pct.get('Disgust', 0) > 0.1:
        recs.add("Negative microexpressions detected - keep a calm or soft-neutral expression.")

    if face_pct.get('Neutral', 0) > 0.85:
        recs.add("Your expression remains very neutral - using small, natural expressions can increase engagement.")

    # -------------------- POSTURE FEEDBACK --------------------
    if pos_pct.get('Slumped', 0) > 0.2:
        recs.add("Your posture is slouched - sit upright with shoulders aligned to project confidence.")

    if pos_pct.get('Leaning', 0) > 0.2:
        recs.add("Excessive leaning detected - keep your body centered in the frame.")

    if pos_pct.get('Upright', 0) > 0.7:
        recs.add("Great job maintaining an upright posture - this enhances your professional presence.")

    # -------------------- VOICE & VOCAL TONE --------------------
    if voice_em in ["Sad", "Fearful"]:
        recs.add("Your voice energy is low - slightly raising your pitch and volume can help convey confidence.")

    if voice_em == "Happy":
        recs.add("Your vocal tone is energetic - this helps in building rapport with the interviewer.")

    # -------------------- SPEECH / TRANSCRIPT FEEDBACK --------------------
    if transcript:
        wpm = transcript.get('wpm', 0)
        fillers = transcript.get('fillers', 0)

        if wpm > 160:
            recs.add("You are speaking too fast - try pacing yourself to improve clarity.")

        if wpm < 90:
            recs.add("Your speech pace is too slow - consider increasing your speed slightly.")

        if fillers > 5:
            recs.add("Reduce filler words (um, uh, like) - pausing briefly is more professional.")

        if len(transcript.get('text', '')) < 20:
            recs.add("Your answers are too short - add more detail and structured explanation.")

    # -------------------- PERSONALITY (OCEAN) TRAIT FEEDBACK --------------------

    # Openness
    if ocean.get('O', 0) < 0.4:
        recs.add("Your responses suggest lower openness - consider offering examples showing creativity or adaptability.")
    else:
        recs.add("You demonstrate good openness - continue highlighting curiosity and adaptability.")

    # Conscientiousness
    if ocean.get('C', 0) < 0.4:
        recs.add("To reflect stronger conscientiousness, structure your answers more systematically.")
    else:
        recs.add("Strong conscientiousness detected - maintain your organized, thoughtful response style.")

    # Extraversion
    if ocean.get('E', 0) < 0.4:
        recs.add("Your communication appears reserved - adding enthusiasm will help convey extraversion and confidence.")
    else:
        recs.add("Good extraversion - your energy levels help keep the conversation engaging.")

    # Agreeableness
    if ocean.get('A', 0) < 0.4:
        recs.add("Your tone suggests low agreeableness - show more empathy or collaborative mindset in your responses.")
    else:
        recs.add("Your communication reflects strong agreeableness - you come across as polite and cooperative.")

    # Neuroticism
    if ocean.get('N', 0) > 0.6:
        recs.add("Signs of stress detected - try regulating breathing and slowing down responses.")
    else:
        recs.add("Low neuroticism detected - you maintain emotional stability during the interview.")

    # ------------------------ GEMINI POWERED RECOMMENDATIONS ------------------------
    try:
        if llm_model:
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

            ai_res = llm_model.generate_content(prompt)
            import json
            gen_r = json.loads(ai_res.text)

            for r in gen_r:
                recs.add(sanitize_text(r))

    except Exception as e:
        print("Gemini Rec Error:", e)

    # ------------------------ FINAL OUTPUT ------------------------
    recs_list = list(recs)
    random.shuffle(recs_list)

    return recs_list[:14]  # return 14 strong recommendations

# ======================================================================
# RUN
# ======================================================================
if __name__ == '__main__':
    app.run(debug=True)
