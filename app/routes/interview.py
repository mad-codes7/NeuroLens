import os
import uuid
import json
import mimetypes
import random
import cv2
import mediapipe as mp
from datetime import datetime
from flask import Blueprint, request, jsonify, render_template, send_file
from gtts import gTTS

import app.extensions as ext
from app.core.vision import process_image, process_video_pipeline, analyze_posture
from app.core.audio import process_video_audio
from app.core.nlp import process_speech_content, calculate_personality_scores, generate_recommendations
from app.services.pdf_service import generate_pdf_universal

interview_bp = Blueprint('interview_bp', __name__)

@interview_bp.route("/interview")
def interview_page():
    return render_template("interview.html")

@interview_bp.route("/interview/start")
def interview_start():
    q = "Tell me about yourself."
    audio_path = f"static/ai_audio/start_{uuid.uuid4()}.mp3"
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gTTS(q, lang="en").save(os.path.join(base_dir, audio_path))
    except Exception:
        audio_path = ""

    return jsonify({
        "text": q,
        "audio": "/" + audio_path if audio_path else ""
    })

@interview_bp.route("/interview/answer", methods=["POST"])
def interview_answer():
    try:
        audio = request.files.get("audio")
        prev_q = request.form.get("question", "")
        if not audio:
            return jsonify({"error": "No audio received"}), 400

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        filename = f"static/ai_audio/{uuid.uuid4()}.webm"
        full_path = os.path.join(base_dir, filename)
        audio.save(full_path)

        transcript = ""
        try:
            if ext.whisper_model:
                transcript = ext.whisper_model.transcribe(full_path)["text"].strip()
            else:
                transcript = "Simulation transcription"
        except Exception:
            transcript = "Could not transcribe audio."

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
            resp = ext.llm_model.generate_content(prompt) if ext.llm_model else None
            text = (resp.text.strip() if resp and getattr(resp, 'text', None) else "")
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
        except Exception:
            data = {
                "score": 60,
                "feedback": ["Good attempt.", "Be more specific in your examples."],
                "next_question": ""
            }

        next_q = data.get("next_question", "").strip()

        if next_q == "":
            return jsonify({
                "transcript": transcript,
                "score": data.get("score", 50),
                "feedback": data.get("feedback", []),
                "done": True
            })

        audio_path = f"static/ai_audio/q_{uuid.uuid4()}.mp3"
        try:
            gTTS(next_q, lang="en").save(os.path.join(base_dir, audio_path))
        except Exception:
            audio_path = ""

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

@interview_bp.route("/interview/finish", methods=["POST"])
def interview_finish():
    try:
        data = request.get_json(silent=True)
        qa = data.get("qa", []) if data else []

        payload = {
            "face_emotion": "",
            "voice_emotion": "",
            "gender": "",
            "posture": "",
            "ocean_scores": {},
            "transcript_data": {"text": ""},
            "recommendations": []
        }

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

@interview_bp.route("/download_interview_pdf", methods=["POST"])
def download_interview_pdf():
    try:
        data = request.get_json(silent=True)
        qa = data.get("qa", [])

        interview_data = {
            "transcript_data": {"text": ""},
            "recommendations": [],
            "ocean_scores": {},
            "face_emotion": "",
            "voice_emotion": "",
            "gender": "",
            "posture": ""
        }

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

@interview_bp.route('/download_report', methods=['POST'])
def download_report():
    try:
        data = request.get_json(silent=True)
        analysis = data.get("analysis", {})
        chart = data.get("chart_image", None)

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

@interview_bp.route('/generate_script', methods=['GET'])
def generate_script():
    try:
        if ext.llm_model:
            prompt = (
                "Generate a short professional first-person interview passage suitable for reading during a practice session. "
                "Length: 6-7 short sentences (around 80-120 words). "
                "Tone: confident, natural, conversational. Output only the paragraph text."
            )
            res = ext.llm_model.generate_content(prompt)
            text = (res.text or "").strip()
            if text:
                return jsonify({'script': text})
    except Exception as e:
        print(f"Gemini generate error: {e}")

    fallbacks = [
        "Hello, my name is John. I am a software engineer with experience building scalable systems. I enjoy solving hard problems and writing clean, maintainable code. In a recent project I improved performance by optimizing database queries and caching. I collaborate closely with designers and QA to deliver reliable features. I’m excited about roles that let me learn new technologies and take ownership of critical services."
    ]
    return jsonify({'script': random.choice(fallbacks)})

@interview_bp.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        file = request.files['file']
        if not file or not file.filename:
            return jsonify({'error': 'No file selected'}), 400

        session_id = str(uuid.uuid4())
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        upload_dir = os.path.join(base_dir, 'static', 'uploads', session_id)
        os.makedirs(upload_dir, exist_ok=True)
        
        filename = file.filename
        file_path = os.path.join(upload_dir, filename)
        file.save(file_path)
        
        mime = mimetypes.guess_type(file_path)[0]
        is_video = filename.lower().endswith(('.mp4','.mov','.avi','.webm','.mkv')) or (mime and mime.startswith('video'))
        is_image = filename.lower().endswith(('.jpg','.jpeg','.png','.webp')) or (mime and mime.startswith('image'))

        resp = {}

        if is_image:
            face_em = process_image(file_path)
            gender = "Unknown"
            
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

            face_pct = {face_em: 1.0}
            pos_pct = {posture: 1.0}
            ocean = calculate_personality_scores(face_pct, pos_pct, "Neutral", "")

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
            frames_dir = os.path.join(base_dir, 'static', 'frames', session_id)
            audio_dir = os.path.join(base_dir, 'static', 'audio', session_id)
            os.makedirs(frames_dir, exist_ok=True)
            os.makedirs(audio_dir, exist_ok=True)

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

            if ext.db is not None:
                try:
                    rec = resp.copy()
                    rec['_id'] = session_id; rec['created_at'] = datetime.utcnow()
                    ext.db.interview_sessions.insert_one(rec)
                except Exception as e:
                    print(f"DB save error: {e}")
        else:
            return jsonify({'error': 'Unsupported file type'}), 400

        return jsonify(resp)
    except Exception as e:
        print(f"Predict error: {e}")
        return jsonify({'error': str(e)}), 500
