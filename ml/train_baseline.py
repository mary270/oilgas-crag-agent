"""scikit-learn baseline for the CRAG relevance-grading task: TF-IDF + Logistic
Regression on (query, chunk_text) -> correct/incorrect/ambiguous.

A classic-ML ablation point against the fine-tuned transformer (ml/train_finetune.py)
and the original LLM grader (crag/grader.py) — does a cheap linear model over
bag-of-words features already get most of the way there, or does the fine-tuned
transformer's contextual understanding meaningfully help? See ml/evaluate.py.

Run from the project root, after ml/build_dataset.py has produced the dataset:
    venv\\Scripts\\python.exe -m ml.train_baseline
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATASET_PATH = Path(__file__).resolve().parent / "data" / "grading_dataset.csv"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "baseline"

RANDOM_STATE = 42


def load_splits():
    df = pd.read_csv(DATASET_PATH)
    df["input_text"] = df["query"] + " [SEP] " + df["chunk_text"]

    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df["label"]
    )
    return train_df, val_df, test_df


def main() -> None:
    train_df, val_df, test_df = load_splits()
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print("Label distribution (train):\n", train_df["label"].value_counts())

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(train_df["input_text"], train_df["label"])

    val_pred = pipeline.predict(val_df["input_text"])
    print("\n--- Validation set ---")
    print(classification_report(val_df["label"], val_pred))

    test_pred = pipeline.predict(test_df["input_text"])
    print("\n--- Test set ---")
    print(classification_report(test_df["label"], test_pred))
    labels = sorted(test_df["label"].unique())
    print("Confusion matrix (rows=true, cols=pred), labels =", labels)
    print(confusion_matrix(test_df["label"], test_pred, labels=labels))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "pipeline.joblib")
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps({"labels": sorted(labels), "train_size": len(train_df)}, indent=2)
    )
    print(f"\nSaved pipeline to {MODEL_DIR / 'pipeline.joblib'}")


if __name__ == "__main__":
    main()
