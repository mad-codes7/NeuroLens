import os
import numpy as np
import librosa
import app.extensions as ext

def process_video_audio(vid, out, sid):
    """
    Audio extractor + emotion classifier.
    Returns: (audio_url, voice_emotion, gender, audio_path, duration)
    """
    try:
        os.makedirs(out, exist_ok=True)
        wav_path = os.path.join(out, "audio.wav")

        cmd = f'ffmpeg -y -i "{vid}" -vn -ac 1 -ar 22050 "{wav_path}"'
        exit_code = os.system(cmd)

        if exit_code != 0 or not os.path.exists(wav_path):
            print("FFMPEG ERROR: Conversion failed")
            return (None, "No Audio", "Unknown", None, 0)

        try:
            y, sr = librosa.load(wav_path, sr=ext.SAMPLE_RATE)
        except Exception as e:
            print("LIBROSA ERROR:", e)
            return (None, "No Audio", "Unknown", wav_path, 0)

        if y is None or len(y) == 0:
            print("AUDIO EMPTY ERROR")
            return (None, "No Audio", "Unknown", wav_path, 0)

        try:
            mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
            feat = np.expand_dims(np.expand_dims(mfccs, 1), 0)
        except Exception as e:
            print("MFCC ERROR:", e)
            return (None, "Error", "Unknown", wav_path, 0)

        try:
            pem, pgen = ext.voice_model.predict(feat, verbose=0)
            voice_em = ext.emotion_le.inverse_transform([np.argmax(pem)])[0].capitalize()
            gender_raw = 1 if float(pgen) > 0.5 else 0
            gender = ext.gender_le.inverse_transform([gender_raw])[0].capitalize()
        except Exception as e:
            print("VOICE MODEL ERROR:", e)
            voice_em = "Unknown"
            gender = "Unknown"

        try:
            duration = librosa.get_duration(y=y, sr=sr)
        except:
            duration = 0

        return (f"/static/audio/{sid}/audio.wav", voice_em, gender, wav_path, duration)

    except Exception as e:
        print("AUDIO PIPELINE FATAL ERROR:", e)
        return (None, "Error", "Unknown", None, 0)
