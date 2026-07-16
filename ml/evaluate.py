"""Three-way comparison on the SAME held-out test set: the scikit-learn baseline
(ml/train_baseline.py), the fine-tuned transformer (ml/train_finetune.py), and the
original LLM grader (crag/grader.py) that labeled the training data in the first
place. Accuracy, macro-F1, confusion matrix, and per-prediction latency for each —
this is the "Model Optimisation: monitor performance, evaluate outputs" story, not
just three separate training scripts with no comparison.

The test split is recreated with the identical random_state/stratify used in both
training scripts, so all three models are scored on exactly the same 72 examples.

Run from the project root, after both training scripts have produced their models:
    venv\\Scripts\\python.exe -m ml.evaluate
"""

import time
from pathlib import Path

import joblib
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from crag.grader import grade_chunk

DATASET_PATH = Path(__file__).resolve().parent / "data" / "grading_dataset.csv"
BASELINE_MODEL_PATH = Path(__file__).resolve().parent / "models" / "baseline" / "pipeline.joblib"
FINETUNED_MODEL_DIR = Path(__file__).resolve().parent / "models" / "finetuned-grader"

RANDOM_STATE = 42
LABELS = ["correct", "incorrect", "ambiguous"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
MAX_LENGTH = 256


def get_test_split() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    _, temp_df = train_test_split(df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["label"])
    _, test_df = train_test_split(temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df["label"])
    return test_df.reset_index(drop=True)


def eval_baseline(test_df: pd.DataFrame) -> dict:
    pipeline = joblib.load(BASELINE_MODEL_PATH)
    input_text = test_df["query"] + " [SEP] " + test_df["chunk_text"]

    start = time.perf_counter()
    preds = pipeline.predict(input_text)
    elapsed = time.perf_counter() - start

    return {
        "name": "scikit-learn baseline (TF-IDF + LogisticRegression)",
        "preds": list(preds),
        "latency_ms": (elapsed / len(test_df)) * 1000,
    }


def eval_finetuned(test_df: pd.DataFrame) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(FINETUNED_MODEL_DIR)
    model.eval()

    preds = []
    start = time.perf_counter()
    with torch.no_grad():
        for _, row in test_df.iterrows():
            inputs = tokenizer(
                row["query"], row["chunk_text"],
                truncation=True, max_length=MAX_LENGTH, padding="max_length", return_tensors="pt",
            )
            logits = model(**inputs).logits
            preds.append(LABELS[logits.argmax(dim=-1).item()])
    elapsed = time.perf_counter() - start

    return {
        "name": "Fine-tuned distilbert-base-uncased",
        "preds": preds,
        "latency_ms": (elapsed / len(test_df)) * 1000,
    }


def eval_llm(test_df: pd.DataFrame) -> dict:
    preds = []
    start = time.perf_counter()
    for _, row in test_df.iterrows():
        try:
            grade = grade_chunk(row["query"], row["chunk_text"])
            preds.append(grade.relevance)
        except Exception as e:  # noqa: BLE001
            print(f"  LLM grading failed, defaulting to 'incorrect': {e}")
            preds.append("incorrect")
    elapsed = time.perf_counter() - start

    return {
        "name": "Original LLM grader (Groq llama-3.1-8b-instant)",
        "preds": preds,
        "latency_ms": (elapsed / len(test_df)) * 1000,
    }


def report(result: dict, y_true: list[str]) -> None:
    preds = result["preds"]
    accuracy = sum(p == t for p, t in zip(preds, y_true)) / len(y_true)
    macro_f1 = f1_score(y_true, preds, average="macro", labels=LABELS, zero_division=0)

    print(f"\n=== {result['name']} ===")
    print(f"accuracy={accuracy:.4f}  macro_f1={macro_f1:.4f}  latency={result['latency_ms']:.1f} ms/prediction")
    cm = confusion_matrix(y_true, preds, labels=LABELS)
    print(f"Confusion matrix (rows=true, cols=pred), labels={LABELS}")
    print(cm)


def main() -> None:
    test_df = get_test_split()
    y_true = list(test_df["label"])
    print(f"Test set: {len(test_df)} examples")
    print(test_df["label"].value_counts())

    report(eval_baseline(test_df), y_true)
    report(eval_finetuned(test_df), y_true)
    report(eval_llm(test_df), y_true)


if __name__ == "__main__":
    main()
