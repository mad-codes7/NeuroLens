# engines.py
import random
import model_loader as ml

def generate_ai_script():
    fallbacks = [
        "Hello, my name is [Name]. I have always been fascinated by how software can solve real-world problems.",
        "My greatest strength is adaptability. In the fast-paced world of technology, I enjoy learning new frameworks.",
        "I handle stress by staying organized. When facing tight deadlines, I prioritize tasks."
    ]
    try:
        if ml.llm_model:
            prompt = (
                "Generate a professional, first-person paragraph for a job candidate to read aloud during an interview practice session. "
                "It should be about 6-8 sentences (approx 80-100 words). Output ONLY the text."
            )
            res = ml.llm_model.generate_content(prompt)
            if getattr(res, "text", None):
                return res.text.strip().replace('"', '')
    except Exception as e:
        print("Gemini script error:", e)
    return random.choice(fallbacks)

def calculate_personality_scores(face_p, posture_p, vocal_em, text=""):
    # simple wrapper using processors if available
    import processors
    return processors.calculate_personality_scores(face_p, posture_p, vocal_em, text)

def generate_recommendations(ocean, fp, pp, dp, ve, dfe, trans):
    import processors
    return processors.generate_recommendations(ocean, fp, pp, dp, ve, dfe, trans)
