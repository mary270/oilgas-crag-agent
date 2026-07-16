# ML: fine-tuning an alternative CRAG grader

Not part of the original 8-phase brief — added afterward to demonstrate classical
ML/fine-tuning skills (PyTorch, scikit-learn) alongside the GenAI/RAG/LangGraph work
in the rest of the repo. The task: can a small, fast, cheap model approximate the
LLM grader's correct/incorrect/ambiguous judgment closely enough to be a real
production alternative, not just a metrics exercise?

## Pipeline

1. **`build_dataset.py`** — pairs template questions (one per common clause topic:
   liability cap, force majeure/pandemic, indemnification, termination, insurance,
   governing law, payment terms, confidentiality) against the corpus's 234 chunks —
   the matching clause, a mismatched clause from the same contract, and a clause
   from a different contract (hard negatives) — then labels each pair using the
   existing LLM grader (`crag/grader.py`) as a teacher. This is knowledge
   distillation: training a small model to approximate a stronger model's judgment
   on a narrow task, at a fraction of the cost.
2. **`augment_ambiguous.py` / `augment_ambiguous_round2.py`** — the initial 431
   pairs produced only **1** ambiguous-labeled example (out of 431!) against 273
   incorrect / 157 correct. The corpus only has 4 contracts with a genuinely
   ambiguous clause (see `data/contracts/MANIFEST.md`), so a generic topic-pairing
   strategy rarely lands on them. Rather than accept an unusable minority class,
   these scripts generate paraphrased queries against the known ambiguous clauses
   and label them the same way, bringing the final total to **15 ambiguous** (of
   477). Still a small minority class — documented honestly below, not hidden.
   Notably, Sterling's and Redrock's ambiguity never showed up even with many
   paraphrases, because their ambiguity only emerges from comparing **two chunks
   together** (a Schedule A vs. a Section 5.2 with a different number) — something
   a single (query, chunk) classifier structurally cannot learn. That's consistent
   with `crag/pipeline.py`'s Ambiguous branch, which combines multiple chunks rather
   than grading any single one as ambiguous.
3. **`train_baseline.py`** — TF-IDF + Logistic Regression, `class_weight="balanced"`
   to avoid the model ignoring the ambiguous minority class.
4. **`train_finetune.py`** — fine-tunes `distilbert-base-uncased` with a **manual
   PyTorch training loop** (Dataset/DataLoader, forward/backward pass, optimizer
   step — not the high-level `Trainer` API, to demonstrate the actual mechanics),
   with an inverse-frequency-weighted cross-entropy loss for the same class-balance
   reason. Model-size choice: this machine has no GPU (CPU-only, i5-11320H,
   ~20GB RAM) — distilbert is a practical ceiling for CPU fine-tuning in a
   reasonable time at this data scale; a larger model would cost much more compute
   for likely no gain on ~330 training examples, and a much smaller model (e.g.
   bert-tiny) would likely underfit the nuanced ambiguous-vs-incorrect distinction.
   Same cost/capability reasoning as the Groq model-tier choice in `crag/llm.py`.
5. **`evaluate.py`** — all three graders (baseline, fine-tuned, original LLM) scored
   on the *identical* held-out test set (same `random_state`/stratify in every
   script). Accuracy, macro-F1, confusion matrix, and per-prediction latency.

## Results (72-example held-out test set)

| Model | Accuracy | Macro-F1 | Latency/prediction |
|---|---|---|---|
| scikit-learn baseline (TF-IDF + LogReg) | 68.1% | 0.591 | 0.2 ms |
| Fine-tuned distilbert-base-uncased | 77.8% | 0.674 | 235 ms |
| Original LLM grader (Groq llama-3.1-8b-instant) | 98.6% | 0.990 | 5258 ms |

**Read this carefully, not naively:** the LLM's near-perfect score is expected, not
impressive on its own — it's the teacher that generated the training labels in the
first place, so this measures how well the student learned from the teacher on this
narrow task, not an independent benchmark against ground truth. The genuinely
useful number is the fine-tuned model recovering ~79% of the LLM's accuracy
(77.8% vs 98.6%) at **~22x lower latency** and zero per-call API cost. That's a
real production tradeoff: if a system needs to grade thousands of chunks and
latency/cost matter, a fine-tuned small model is a defensible choice even at a real
accuracy cost; if grading volume is low and accuracy matters most, keep the LLM.
This is exactly the kind of "Model Optimisation: monitor performance, evaluate
outputs" judgment call worth raising in an interview.

## Using the fine-tuned model in the actual pipeline

Not just a notebook metric — it's wired in as a real swappable backend
(`crag/grader.py`), selected via env var:

```
GRADER_BACKEND=finetuned   # default is "llm"
```

Verified end-to-end through the full LangGraph pipeline (`graph/build.py`) with
`GRADER_BACKEND=finetuned` set — correctly graded all three retrieved chunks for
the Falcon Well Services example and produced the same correct answer as the LLM
backend.

## Known limitations (kept honest, not hidden)

- **Ambiguous class is thin** (15 of 477 examples, ~3%). Both the baseline and
  fine-tuned model achieve perfect recall on the 2 ambiguous test examples but this
  is not a statistically meaningful sample size — treat the ambiguous-class numbers
  as directional, not a reliable estimate.
- **Rate-limit-constrained dataset size.** Groq's free tier rate-limited most of
  the ~450 labeling calls (retried automatically, just slow) — the dataset is
  intentionally kept to a few hundred examples rather than thousands, appropriate
  for a demo but a production system would want a larger, more diverse set.
- **No hyperparameter search.** 4 epochs, one learning rate, one model size — a
  real deployment would want to sweep these, especially given how small the
  training set is (distilbert clearly starts overfitting by epoch 4 — val
  macro-F1 peaks at epoch 3 in one run — early stopping on val macro-F1, already
  implemented, is doing real work here).

## Setup

```
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only, no GPU needed
pip install -r requirements.txt   # transformers, scikit-learn, pandas already listed

venv\Scripts\python.exe -m ml.build_dataset             # ~10-20 min (LLM-labeled, rate-limited)
venv\Scripts\python.exe -m ml.augment_ambiguous          # ~1 min
venv\Scripts\python.exe -m ml.augment_ambiguous_round2    # ~1 min
venv\Scripts\python.exe -m ml.train_baseline              # seconds
venv\Scripts\python.exe -m ml.train_finetune              # ~10-15 min on CPU
venv\Scripts\python.exe -m ml.evaluate                    # ~5 min (re-runs the LLM grader on the test set)
```
