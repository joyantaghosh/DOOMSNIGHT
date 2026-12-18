"""Fine-tune xlm-roberta-base for prompt injection & jailbreak detection."""

from .paths import DATA, MODEL_DIR, CHECKPOINTS
import shutil

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "xlm-roberta-base"
DATA_DIR = (DATA / "processed")
OUTPUT_DIR = MODEL_DIR
MAX_LENGTH = 512


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_threshold(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def main() -> None:
    if not (DATA_DIR / "train.csv").exists():
        raise FileNotFoundError("Run `python -m ml.prepare_data` first to generate data/processed/*.csv")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(tokenize_batch, batched=True)
    val_ds = Dataset.from_pandas(val_df[["text", "label"]]).map(tokenize_batch, batched=True)
    test_ds = Dataset.from_pandas(test_df[["text", "label"]]).map(tokenize_batch, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "SAFE", 1: "MALICIOUS"},
        label2id={"SAFE": 0, "MALICIOUS": 1},
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(CHECKPOINTS / "xlm-roberta-firewall"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=45,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,  # Effective batch size = 16
        bf16=use_bf16,
        activation_checkpointing=True,
        logging_steps=25,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Save best model & tokenizer, then remove temporary checkpoints to save disk space
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    shutil.rmtree(str(CHECKPOINTS / "xlm-roberta-firewall"), ignore_errors=True)
    print(f"\nSaved best model to {OUTPUT_DIR}/ (cleaned up temporary checkpoints)")

    # Sweep thresholds on validation set to minimize False Positive Rate
    val_out = trainer.predict(val_ds)
    val_probs = torch.softmax(torch.tensor(val_out.predictions), dim=-1)[:, 1].numpy()
    val_labels = val_df["label"].to_numpy()

    print("\n--- Validation Threshold Sweep ---")
    for thr in (0.50, 0.60, 0.70, 0.80, 0.90):
        m = evaluate_threshold(val_probs, val_labels, thr)
        print(
            f"thr={m['threshold']:.2f} | P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} | FPR={m['fpr']:.3f}"
        )

    # Final evaluation on held-out test set
    test_out = trainer.predict(test_ds)
    test_probs = torch.softmax(torch.tensor(test_out.predictions), dim=-1)[:, 1].numpy()
    test_df["prob_malicious"] = test_probs
    test_df["pred"] = (test_probs >= 0.50).astype(int)

    overall = evaluate_threshold(test_probs, test_df["label"].to_numpy(), 0.50)
    print(
        f"\n--- Test Set (thr=0.50) ---\n"
        f"P={overall['precision']:.3f} R={overall['recall']:.3f} "
        f"F1={overall['f1']:.3f} | FPR={overall['fpr']:.3f}"
    )

    print("\n--- Test Breakdown by Source ---")
    for source, grp in test_df.groupby("source"):
        acc = accuracy_score(grp["label"], grp["pred"])
        print(f"  {source:32s} | n={len(grp):3d} | acc={acc:.3f}")


if __name__ == "__main__":
    main()
