import argparse
import json
from pathlib import Path

import evaluate
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


LABEL_MAP = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune BERT for hate speech detection.")
    parser.add_argument("--data", default="cleaned_dataset.csv", help="Path to the dataset CSV.")
    parser.add_argument("--text-column", default="tweet", help="Text column to train on.")
    parser.add_argument("--label-column", default="class", help="Label column.")
    parser.add_argument("--model-name", default="distilbert-base-uncased", help="Hugging Face base model.")
    parser.add_argument("--output-dir", default="bert_hate_model", help="Directory to save the trained model.")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional smaller sample for quick testing before full training.",
    )
    return parser.parse_args()


def load_data(args):
    df = pd.read_csv(args.data)
    required = {args.text_column, args.label_column}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")

    df = df.dropna(subset=[args.text_column, args.label_column]).copy()
    df[args.text_column] = df[args.text_column].astype(str).str.strip()
    df = df[df[args.text_column] != ""]
    df[args.label_column] = df[args.label_column].astype(int)

    if args.sample_size:
        sample_size = min(args.sample_size, len(df))
        df = df.sample(n=sample_size, random_state=args.seed)

    train_df, eval_df = train_test_split(
        df[[args.text_column, args.label_column]],
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df[args.label_column],
    )
    return train_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    train_df, eval_df = load_data(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(
            batch[args.text_column],
            truncation=True,
            max_length=args.max_length,
        )

    train_dataset = Dataset.from_pandas(train_df.rename(columns={args.label_column: "labels"}))
    eval_dataset = Dataset.from_pandas(eval_df.rename(columns={args.label_column: "labels"}))
    train_dataset = train_dataset.map(tokenize, batched=True)
    eval_dataset = eval_dataset.map(tokenize, batched=True)

    columns_to_remove = [args.text_column]
    train_dataset = train_dataset.remove_columns(columns_to_remove)
    eval_dataset = eval_dataset.remove_columns(columns_to_remove)

    id2label = {idx: label for idx, label in LABEL_MAP.items()}
    label2id = {label: idx for idx, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_MAP),
        id2label=id2label,
        label2id=label2id,
    )

    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy.compute(predictions=predictions, references=labels)["accuracy"],
            "macro_f1": f1.compute(
                predictions=predictions,
                references=labels,
                average="macro",
            )["f1"],
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    predictions = trainer.predict(eval_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=-1)

    print("\n===== BERT Model =====")
    print(json.dumps(metrics, indent=2))
    print(
        "\nClassification Report:\n",
        classification_report(eval_df[args.label_column], pred_labels, zero_division=0),
    )
    print("\nConfusion Matrix:\n", confusion_matrix(eval_df[args.label_column], pred_labels))

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metadata = {
        "base_model": args.model_name,
        "text_column": args.text_column,
        "label_column": args.label_column,
        "label_map": LABEL_MAP,
        "max_length": args.max_length,
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBERT model saved successfully in: {output_dir}")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
