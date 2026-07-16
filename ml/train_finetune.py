"""Fine-tunes a small pretrained transformer for the same 3-class CRAG grading task
as the scikit-learn baseline (ml/train_baseline.py), using a manual PyTorch training
loop rather than the high-level Trainer API — Dataset/DataLoader, forward/backward
pass, optimizer step, and a train/val loop, written out explicitly.

Model choice: distilbert-base-uncased. This machine has no GPU (CPU-only,
i5-11320H, ~20GB RAM) — distilbert is a practical ceiling for CPU fine-tuning in a
reasonable time on a few-hundred-example training set; a larger model (bert-base,
roberta) would take much longer for likely no accuracy gain at this data scale, and
a much smaller model (e.g. bert-tiny) would probably underfit the nuanced
ambiguous-vs-incorrect distinction. Same cost/capability tradeoff reasoning as the
Groq model-tier choice in crag/llm.py.

Run from the project root, after ml/build_dataset.py has produced the dataset:
    venv\\Scripts\\python.exe -m ml.train_finetune
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATASET_PATH = Path(__file__).resolve().parent / "data" / "grading_dataset.csv"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "finetuned-grader"

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 4
LEARNING_RATE = 2e-5
RANDOM_STATE = 42

LABELS = ["correct", "incorrect", "ambiguous"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


class GradingDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer):
        self.encodings = tokenizer(
            list(df["query"]),
            list(df["chunk_text"]),
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt",
        )
        self.labels = torch.tensor([LABEL_TO_ID[label] for label in df["label"]])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def evaluate(model, loader, device, class_weights) -> tuple[float, float, float]:
    """Returns (loss, accuracy, macro_f1). Macro-F1 matters more than accuracy here
    — the dataset is heavily imbalanced (see ml/README.md), so a model that always
    predicts the majority class would still score well on accuracy alone."""
    from sklearn.metrics import f1_score

    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / total, correct / total, macro_f1


def main() -> None:
    device = torch.device("cpu")
    print(f"Device: {device}")

    df = pd.read_csv(DATASET_PATH)
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df["label"])
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print("Label distribution (train):\n", train_df["label"].value_counts())

    # Inverse-frequency class weights (same "balanced" idea as sklearn's
    # class_weight="balanced" in ml/train_baseline.py) — the dataset is
    # heavily skewed toward "incorrect" (see ml/README.md), so an unweighted loss
    # would let the model ignore the "ambiguous" minority class entirely.
    weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(LABELS)),
        y=np.array([LABEL_TO_ID[label] for label in train_df["label"]]),
    )
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    print(f"Class weights ({LABELS}): {weights}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=len(LABELS))
    model.to(device)

    train_loader = DataLoader(GradingDataset(train_df, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(GradingDataset(val_df, tokenizer), batch_size=BATCH_SIZE)
    test_loader = DataLoader(GradingDataset(test_df, tokenizer), batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_f1 = -1.0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_df)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device, class_weights)
        print(
            f"epoch {epoch}/{EPOCHS}  train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_macro_f1={val_f1:.4f}"
        )

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

    # Reload the best checkpoint (by val macro-F1) for the final test-set numbers.
    best_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    best_model.to(device)
    test_loss, test_acc, test_f1 = evaluate(best_model, test_loader, device, class_weights)
    print(
        f"\nBest val_macro_f1={best_val_f1:.4f} | "
        f"test_loss={test_loss:.4f}  test_acc={test_acc:.4f}  test_macro_f1={test_f1:.4f}"
    )

    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(
            {"labels": LABELS, "base_model": BASE_MODEL, "test_acc": test_acc, "test_macro_f1": test_f1},
            indent=2,
        )
    )
    print(f"Saved best checkpoint to {MODEL_DIR}")


if __name__ == "__main__":
    main()
