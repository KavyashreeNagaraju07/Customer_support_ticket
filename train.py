import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from .config import Paths, Columns
from .data import build_text

print("✅ Training started...", flush=True)

def train_model(df, text, label, model_path, report_path):
    X_train, X_test, y_train, y_test = train_test_split(
        text, df[label].astype(str), test_size=0.2, random_state=42
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
    lowercase=True,
    max_features=30_000,   # reduced from 120k
    ngram_range=(1, 1),    # only unigrams for speed
    min_df=3
)),

        ("clf", LogisticRegression(max_iter=2000))
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)

    joblib.dump(pipe, model_path)
    report_path.write_text(json.dumps({"accuracy": acc}, indent=2))

def main():
    paths = Paths()
    cols = Columns()

    print("✅ Step 1: Reading CSV from:", paths.data_raw)

    df = pd.read_csv(paths.data_raw)
    print("✅ Step 2: CSV loaded. Rows:", len(df), "Columns:", list(df.columns))

    # Drop rows missing required pieces
    df = df.dropna(subset=[cols.text_body, cols.target_queue, cols.target_priority]).copy()
    print("✅ Step 3: After dropping missing labels/body. Rows:", len(df))

    text = build_text(df, cols)
    print("✅ Step 4: Text built. Example length:", len(text.iloc[0]) if len(text) else 0)

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    print("✅ Step 5: Ensured models/ and reports/ folders exist")

    q_model_path = paths.models_dir / "queue_model.pkl"
    q_report_path = paths.reports_dir / "queue_report.json"
    p_model_path = paths.models_dir / "priority_model.pkl"
    p_report_path = paths.reports_dir / "priority_report.json"

    print("🚀 Step 6: Training QUEUE model...")
    q_acc = train_one(df, text, cols.target_queue, q_model_path, q_report_path)
    print("✅ QUEUE training done. Accuracy:", round(q_acc, 4))

    print("🚀 Step 7: Training PRIORITY model...")
    p_acc = train_one(df, text, cols.target_priority, p_model_path, p_report_path)
    print("✅ PRIORITY training done. Accuracy:", round(p_acc, 4))

    print("🎉 DONE. Saved models + reports:")
    print(" -", q_model_path)
    print(" -", p_model_path)
    print(" -", q_report_path)
    print(" -", p_report_path)
