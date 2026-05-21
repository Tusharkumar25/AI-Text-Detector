from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

from transformers import GPT2LMHeadModel, GPT2TokenizerFast

import torch
import math
import os

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)

CORS(app)

# -----------------------------
# Global Variables
# -----------------------------

tokenizer = None
model = None

# -----------------------------
# Load Model Function
# -----------------------------

def load_model():

    global tokenizer
    global model

    if tokenizer is None or model is None:

        model_id = "gpt2"

        tokenizer = GPT2TokenizerFast.from_pretrained(model_id)

        model = GPT2LMHeadModel.from_pretrained(model_id)

        model.eval()

# -----------------------------
# Home Route
# -----------------------------

@app.route("/")
def home():

    return render_template("index.html")

# -----------------------------
# Calculate Perplexity
# -----------------------------

def calculate_perplexity(text):

    load_model()

    encodings = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    input_ids = encodings.input_ids

    with torch.no_grad():

        outputs = model(
            input_ids,
            labels=input_ids
        )

        loss = outputs.loss

    perplexity = math.exp(loss.item())

    return perplexity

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

        perplexity = calculate_perplexity(text)

        if perplexity < 40:

            label = "AI Generated"

            confidence = round(
                min(99, 100 - perplexity),
                2
            )

        else:

            label = "Human Written"

            confidence = round(
                min(99, perplexity / 2),
                2
            )

        return jsonify({

            "label": label,

            "score": confidence,

            "perplexity": round(perplexity, 2)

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