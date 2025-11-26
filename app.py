from flask import Flask, render_template, request, jsonify
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# If you haven't installed nltk data on this machine, run those lines once (commented)
# nltk.download('stopwords')
# nltk.download('punkt')
# nltk.download('wordnet')
# nltk.download('punkt_tab')

app = Flask(__name__)

# Load model and vectorizer
with open("hate_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Label mapping (same as used in training)
LABEL_MAP = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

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

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("tweet", "")
    cleaned = clean_text(text)
    if cleaned.strip() == "":
        return render_template("index.html", error="Please enter some text to analyze.", tweet=text)

    X = vectorizer.transform([cleaned])
    pred = model.predict(X)[0]
    label = LABEL_MAP.get(int(pred), "Unknown")
    return render_template("index.html", tweet=text, prediction=label)

# JSON API endpoint
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json() or {}
    text = data.get("text", "")
    cleaned = clean_text(text)
    if cleaned.strip() == "":
        return jsonify({"error": "Empty or invalid text"}), 400

    X = vectorizer.transform([cleaned])
    pred = model.predict(X)[0]
    label = LABEL_MAP.get(int(pred), "Unknown")
    return jsonify({"label": label, "label_id": int(pred)})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
