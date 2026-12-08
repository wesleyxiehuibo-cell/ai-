from pathlib import Path

import joblib
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "sentiment_model.joblib"

if not MODEL_FILE.exists():
    raise FileNotFoundError("?曆??唳芋??隢??瑁? train.py")

app = Flask(__name__)
model = joblib.load(MODEL_FILE)

LABEL_MAP = {
    "positive": "\u6b63\u9762",
    "negative": "\u8ca0\u9762",
    "neutral": "\u4e2d\u6027",
}

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    sentence = ""

    if request.method == "POST":
        sentence = request.form.get("sentence", "").strip()
        if sentence:
            prediction = model.predict([sentence])[0]
            result = LABEL_MAP.get(str(prediction), str(prediction))

    return render_template(
        "index.html",
        result=result,
        sentence=sentence,
    )

if __name__ == "__main__":
    app.run()
