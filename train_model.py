from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from preprocessing import normalize_text

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "messages.csv"
MODEL_PATH = ROOT / "model.joblib"

def main():
    df = pd.read_csv(DATA_PATH)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain columns named: text,label")

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).map(normalize_text)
    df["label"] = df["label"].astype(str)

    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain at least two different labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=42,
        stratify=df["label"]
    )

    model = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                     sublinear_tf=True, analyzer="word")),
            ("char", TfidfVectorizer(ngram_range=(2, 5), min_df=1,
                                     sublinear_tf=True, analyzer="char"))
        ])),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print("\nEvaluation on the small demonstration dataset:")
    print(classification_report(y_test, predictions, zero_division=0))

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")
    print("Important: demonstration scores are not evidence of real-world safety or accuracy.")

if __name__ == "__main__":
    main()
