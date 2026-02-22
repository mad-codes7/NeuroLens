# NeuroLens 🧠

A multimodal emotion and personality analysis platform that uses **facial expression recognition**, **voice emotion detection**, **NLP-based text analysis**, and **posture estimation** to provide deep behavioral insights.

## Features

- 🎭 **Facial Emotion Recognition** — Real-time emotion detection from images/videos using a CNN model
- 🎙️ **Voice Emotion Analysis** — Audio-based emotion classification using MFCC features
- 📝 **Speech Transcription & NLP** — Automatic transcription (via Whisper) with content analysis
- 🧍 **Posture Estimation** — MediaPipe-powered body posture analysis
- 🌊 **OCEAN Personality Scoring** — Big Five personality trait estimation
- 🤖 **AI Interview Simulator** — Practice interviews with Gemini-powered evaluation
- 📄 **PDF Report Generation** — Download detailed analysis reports

## Tech Stack

- **Backend**: Python, Flask
- **ML/DL**: TensorFlow/Keras, OpenCV, MediaPipe, Librosa
- **AI**: Google Gemini API, OpenAI Whisper
- **Database**: MongoDB Atlas
- **Frontend**: HTML, CSS, JavaScript

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/NeuroLens.git
cd NeuroLens
```

### 2. Create and activate virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
Create a `.env` file in the root directory:
```
MONGO_URI=your_mongodb_connection_string
GEMINI_API_KEY=your_gemini_api_key
```

### 5. Run the application
```bash
python app.py
```

## Project Structure
```
NeuroLens/
├── app.py                 # Main Flask application
├── engines.py             # Analysis engine helpers
├── processors.py          # Data processing pipelines
├── nlp_engine.py          # NLP text analysis
├── model_loader.py        # ML model loader
├── report_generator.py    # Report generation utilities
├── train_model.py         # Face emotion model training
├── train_voice_model.py   # Voice emotion model training
├── templates/             # HTML templates
├── static/                # CSS, JS, assets
├── requirements.txt       # Python dependencies
└── .env                   # Environment variables (not in repo)
```

## License

This project is for educational and research purposes.
