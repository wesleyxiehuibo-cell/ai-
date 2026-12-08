from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data.csv"
MODEL_FILE = BASE_DIR / "sentiment_model.joblib"

df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[df["text"] != ""]

expected = {"positive", "negative", "neutral"}
found = set(df["label"])

print("Label counts:")
print(df["label"].value_counts())

if found != expected:
    raise ValueError(
        f"Invalid labels. Expected {expected}, found {found}"
    )

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(df["text"], df["label"])
joblib.dump(model, MODEL_FILE)

print("Training complete:", MODEL_FILE)
print("Sample predictions:")
for label in sorted(expected):
    text = df.loc[df["label"] == label, "text"].iloc[0]
    prediction = model.predict([text])[0]
    print(label, "->", prediction)
