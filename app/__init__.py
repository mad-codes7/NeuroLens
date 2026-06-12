import os
from flask import Flask

def create_app():
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Folders
    UPLOAD_FOLDER = os.path.join(base_dir, 'app', 'static', 'uploads')
    FRAMES_FOLDER = os.path.join(base_dir, 'app', 'static', 'frames')
    AUDIO_FOLDER = os.path.join(base_dir, 'app', 'static', 'audio')
    AI_AUDIO_FOLDER = os.path.join(base_dir, 'app', 'static', 'ai_audio')
    
    for f in [UPLOAD_FOLDER, FRAMES_FOLDER, AUDIO_FOLDER, AI_AUDIO_FOLDER]:
        os.makedirs(f, exist_ok=True)

    from app.extensions import init_extensions
    init_extensions()

    from app.routes.main import main_bp
    from app.routes.interview import interview_bp
    
    app.register_blueprint(main_bp)
    app.register_blueprint(interview_bp)

    return app
