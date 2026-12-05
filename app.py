from pathlib import Path
import joblib
from flask import Flask, render_template, request
from preprocessing import normalize_text

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # limit input size

LABEL_INFO = {
    "normal": {
        "title": "No category flag from this prototype",
        "message": "The model did not identify one of the trained warning categories.",
        "css": "normal",
        "guidance": "This result is not proof that a message is safe. If something feels wrong, talk to someone you trust."
    },
    "cyberbullying": {
        "title": "Possible cyberbullying language",
        "message": "The text may contain insulting, targeting or harassing language.",
        "css": "bullying",
        "guidance": "Do not retaliate. Save relevant evidence if it is safe, block or report the account, and speak to a trusted adult or school staff member."
    },
    "emotional_distress": {
        "title": "Possible emotional-distress signal",
        "message": "The text may express sadness, isolation or emotional difficulty.",
        "css": "distress",
        "guidance": "Respond kindly and without judgement. Encourage the person to speak with a trusted adult, counsellor or qualified professional."
    },
    "urgent_support": {
        "title": "Potential urgent-support signal",
        "message": "The text may indicate that the person needs immediate human support.",
        "css": "urgent",
        "guidance": "Do not rely on this prediction alone. If this is about you, tell a trusted adult now and stay with a supportive person. If someone may be in immediate danger, contact local emergency services or go to the nearest emergency department."
    }
}

def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    original_text = ""
    if request.method == "POST":
        original_text = request.form.get("message", "").strip()
        if not original_text:
            result = {"error": "Please enter a message to analyse."}
        elif len(original_text) > 2000:
            result = {"error": "Please keep the message under 2,000 characters."}
        else:
            model = load_model()
            if model is None:
                result = {"error": "The model is not trained yet. Run: python train_model.py"}
            else:
                cleaned = normalize_text(original_text)
                prediction = str(model.predict([cleaned])[0])
                info = LABEL_INFO.get(prediction, LABEL_INFO["normal"]).copy()
                # Do not show model probability as a measure of actual danger.
                result = {"label": prediction, **info}

    return render_template("index.html", result=result, original_text=original_text)

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run(debug=True)
