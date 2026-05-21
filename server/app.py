from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import re

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)

CORS(app)

# -----------------------------
# Home Route
# -----------------------------

@app.route("/")
def home():

    return render_template("index.html")

# -----------------------------
# AI Detection Logic
# -----------------------------

def detect_ai_text(text):

    words = text.split()

    sentences = re.split(r'[.!?]+', text)

    avg_sentence_length = len(words) / max(len(sentences), 1)

    unique_words = len(set(words))

    lexical_diversity = unique_words / max(len(words), 1)

    ai_score = 0

    # Long structured sentences
    if avg_sentence_length > 18:
        ai_score += 35

    # Repetitive vocabulary
    if lexical_diversity < 0.55:
        ai_score += 30

    # AI-like keywords
    ai_keywords = [

        "furthermore",
        "moreover",
        "therefore",
        "consequently",
        "additionally",
        "artificial intelligence",
        "machine learning",
        "in conclusion",
        "significantly"

    ]

    for keyword in ai_keywords:

        if keyword.lower() in text.lower():

            ai_score += 5

    ai_score = min(ai_score, 99)

    if ai_score >= 50:

        label = "AI Generated"

    else:

        label = "Human Written"

    return label, ai_score

# -----------------------------
# Analyze Route
# -----------------------------

@app.route("/analyze", methods=["POST"])

def analyze():

    try:

        text = request.form["text"]

        if not text.strip():

            return jsonify({
                "error": "Empty text!"
            }), 400

        label, score = detect_ai_text(text)

        return jsonify({

            "label": label,

            "score": score

        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500

# -----------------------------
# Run App
# -----------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )