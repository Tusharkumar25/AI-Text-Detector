from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch
import math

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)

CORS(app)

model_id = "gpt2"

tokenizer = GPT2TokenizerFast.from_pretrained(model_id)
model = GPT2LMHeadModel.from_pretrained(model_id)

@app.route("/")
def home():
    return render_template("index.html")

def calculate_perplexity(text):

    encodings = tokenizer(text, return_tensors="pt")

    input_ids = encodings.input_ids

    with torch.no_grad():

        outputs = model(input_ids, labels=input_ids)

        loss = outputs.loss

    perplexity = math.exp(loss.item())

    return perplexity

@app.route("/analyze", methods=["POST"])
def analyze():

    text = request.form["text"]

    perplexity = calculate_perplexity(text)

    if perplexity < 40:
        label = "AI Generated"
    else:
        label = "Human Written"

    confidence = round(min(99, abs(100 - perplexity)), 2)

    return jsonify({
        "label": label,
        "score": confidence,
        "perplexity": round(perplexity, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)