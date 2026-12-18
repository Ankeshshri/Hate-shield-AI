from flask import Flask, render_template, request, jsonify
from pathlib import Path
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# If you haven't installed nltk data on this machine, run those lines once (commented)
# nltk.download('stopwords')
# nltk.download('punkt')
# nltk.download('wordnet')
# nltk.download('punkt_tab')

app = Flask(__name__)

# Label mapping (same as used in training)
LABEL_MAP = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

BASE_DIR = Path(__file__).resolve().parent
BERT_MODEL_DIR = BASE_DIR / "bert_hate_model"
TFIDF_MODEL_PATH = BASE_DIR / "hate_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
bert_model = None
bert_tokenizer = None
model_type = "tfidf"

if (BERT_MODEL_DIR / "config.json").exists() and (
    (BERT_MODEL_DIR / "model.safetensors").exists() or (BERT_MODEL_DIR / "pytorch_model.bin").exists()
):
    bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR)
    bert_model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
    bert_model.eval()
    model = None
    vectorizer = None
    model_type = "bert"
else:
    with open(TFIDF_MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

# Setup NLTK helpers
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """Minimal cleaning (same steps used in preprocessing.py)."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www.\S+", "", text)        # remove URLs
    text = re.sub(r"@\w+", "", text)                  # remove mentions
    text = re.sub(r"#\w+", "", text)                  # remove hashtags
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    text = re.sub(r"\d+", "", text)                   # remove numbers
    text = text.strip()

    # Tokenize, remove stopwords, lemmatize (keeps preprocessing consistent)
    try:
        tokens = nltk.word_tokenize(text)
    except Exception:
        # fallback: split by whitespace
        tokens = text.split()
    tokens = [lemmatizer.lemmatize(tok) for tok in tokens if tok not in stop_words]
    return " ".join(tokens)

def predict_label(text: str):
    if model_type == "bert":
        inputs = bert_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        )
        with torch.no_grad():
            outputs = bert_model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)[0]
            pred = int(torch.argmax(probabilities).item())
            confidence = float(probabilities[pred].item())
        return pred, LABEL_MAP.get(pred, "Unknown"), confidence

    cleaned = clean_text(text)
    if cleaned.strip() == "":
        return None, None, None

    X = vectorizer.transform([cleaned])
    pred = int(model.predict(X)[0])
    return pred, LABEL_MAP.get(pred, "Unknown"), None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("tweet", "")
    if text.strip() == "":
        return render_template("index.html", error="Please enter some text to analyze.", tweet=text)

    pred, label, confidence = predict_label(text)
    if pred is None:
        return render_template("index.html", error="Please enter some text to analyze.", tweet=text)

    return render_template(
        "index.html",
        tweet=text,
        prediction=label,
        confidence=confidence,
        model_type=model_type.upper(),
    )

# JSON API endpoint
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json() or {}
    text = data.get("text", "")
    if text.strip() == "":
        return jsonify({"error": "Empty or invalid text"}), 400

    pred, label, confidence = predict_label(text)
    if pred is None:
        return jsonify({"error": "Empty or invalid text"}), 400

    return jsonify({
        "label": label,
        "label_id": pred,
        "confidence": confidence,
        "model_type": model_type,
    })

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5001)
