import os
import cv2
import numpy as np
import math
from collections import Counter
import mediapipe as mp

import app.extensions as ext

def process_image(path):
    frame = cv2.imread(path)
    if frame is None: return "Error"
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if ext.face_cascade is None or ext.face_cascade.empty(): return "Error"
    faces = ext.face_cascade.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0: return "No Face"
    (x,y,w,h) = faces[0]
    roi = cv2.resize(gray[y:y+h, x:x+w], (ext.IMG_WIDTH, ext.IMG_HEIGHT))
    roi = np.expand_dims(np.expand_dims(roi, -1), 0) / 255.0
    if ext.face_model is None: return "Error"
    pred = ext.face_model.predict(roi, verbose=0)
    return ext.FACE_EMOTION_LABELS[int(np.argmax(pred))]

def analyze_posture(landmarks):
    try:
        nose = landmarks[mp.solutions.pose.PoseLandmark.NOSE.value]
        ls   = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value]
        rs   = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value]
        lh   = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP.value]
        rh   = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP.value]

        if min(ls.visibility, rs.visibility, lh.visibility, rh.visibility) < 0.5:
            return "Undetermined"

        shoulder_angle = abs(math.degrees(math.atan2(rs.y - ls.y, rs.x - ls.x)))
        mid_shoulder_y = (ls.y + rs.y) / 2
        mid_hip_y = (lh.y + rh.y) / 2

        back_incline = abs(math.degrees(math.atan2(mid_shoulder_y - mid_hip_y,
                                                   (ls.x + rs.x)/2 - (lh.x + rh.x)/2)))

        forward_head = abs(nose.x - (ls.x + rs.x)/2)

        if forward_head > 0.08:
            return "Forward Head"
        if back_incline > 25:
            return "Leaning"
        if (mid_shoulder_y - nose.y) < 0.13:
            return "Slumped"
        return "Upright"
    except Exception as e:
        print("Posture Error:", e)
        return "Undetermined"

def process_video_pipeline(path, frames_dir, sid):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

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

            if fc % 15 == 0:
                analyzed += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                faces = ext.face_cascade.detectMultiScale(gray, 1.1, 5) if ext.face_cascade is not None and not ext.face_cascade.empty() else []
                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    try:
                        roi = cv2.resize(gray[y:y+h, x:x+w], (ext.IMG_WIDTH, ext.IMG_HEIGHT))
                        roi = np.expand_dims(np.expand_dims(roi, -1), 0) / 255.0
                        pred = ext.face_model.predict(roi, verbose=0)
                        emo = ext.FACE_EMOTION_LABELS[int(np.argmax(pred))]
                    except Exception:
                        emo = "Neutral"

                    total_emo[emo] += 1
                    seg_emo.append(emo)
                    eye_frames += 1
                else:
                    total_emo["No Face"] += 1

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

                if analyzed % 4 == 0:
                    fn = f"f_{fc}.jpg"
                    try:
                        cv2.imwrite(os.path.join(frames_dir, fn), frame)
                        frame_urls.append(f"/static/frames/{sid}/{fn}")
                    except Exception:
                        pass

            if fc > 0 and frames_per_seg>0 and fc % frames_per_seg == 0:
                emo_clean = [e for e in seg_emo if e not in ["No Face", "Undetermined"]]
                pos_clean = [p for p in seg_pos if p not in ["Undetermined"]]

                segment_feedback = []
                suggestion = ""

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

                if not emo_clean and not pos_clean:
                    segment_feedback.append("No face detected")
                    suggestion = "Ensure your face is visible to the camera."

                segment_start = (fc - frames_per_seg) / fps if fps else 0
                time_str = f"{int(segment_start // 60)}:{int(segment_start % 60):02d}"

                timeline.append({
                    "time": segment_start,
                    "time_str": time_str,
                    "issues": segment_feedback,
                    "suggestion": suggestion.strip() if suggestion else "Good composure"
                })

                seg_emo, seg_pos = [], []

            fc += 1

    cap.release()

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
