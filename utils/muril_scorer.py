"""
MuRIL-based Hindi/Hinglish financial sentiment scorer for IntelliStock v5.
Falls back to a lexicon-based scorer if the fine-tuned checkpoint is missing.
"""
import os

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MURIL_MODEL_ID = "google/muril-base-cased"

HINDI_POSITIVE_WORDS = [
    "मुनाफा", "लाभ", "वृद्धि", "तेजी", "बढ़त", "उछाल", "रिकॉर्ड",
    "profit", "gain", "growth", "rally", "surge", "record", "strong",
]
HINDI_NEGATIVE_WORDS = [
    "नुकसान", "गिरावट", "मंदी", "घाटा", "कमजोर", "गिरा", "डूबा",
    "loss", "fall", "decline", "weak", "crash", "drop", "slump",
]


class MuRILScorer:
    """Score Hindi and Hinglish financial headlines in [-1, +1]."""

    def __init__(self, model_path: str = "models/muril_finetuned"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        """Load fine-tuned checkpoint if available, else use lexicon fallback."""
        if os.path.exists(model_path):
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_path
                ).to(self.device)
                self.use_model = True
                print(f"[MuRIL] Loaded fine-tuned checkpoint from {model_path}")
                return
            except Exception as e:
                print(f"[MuRIL] Failed to load checkpoint: {e}")
        print("[MuRIL] Fine-tuned checkpoint not found. Using lexicon fallback.")
        self.use_model = False

    def score(self, texts: list[str]) -> list[float]:
        """Return list of scores in [-1, +1]. Positive = bullish."""
        if not texts:
            return []
        if self.use_model:
            return self._score_with_model(texts)
        return self._score_with_lexicon(texts)

    def _score_with_model(self, texts: list[str]) -> list[float]:
        """Run inference through the fine-tuned MuRIL model."""
        self.model.eval()
        scores = []
        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                enc = self.tokenizer(
                    batch, return_tensors="pt",
                    truncation=True, max_length=128, padding=True
                ).to(self.device)
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                # label 0=negative, 1=neutral, 2=positive
                batch_scores = (probs[:, 2] - probs[:, 0]).tolist()
                scores.extend(batch_scores)
        return scores

    def _score_with_lexicon(self, texts: list[str]) -> list[float]:
        """Simple lexicon-based fallback for Hindi/Hinglish."""
        scores = []
        for text in texts:
            tl = text.lower()
            pos = sum(1 for w in HINDI_POSITIVE_WORDS if w in tl)
            neg = sum(1 for w in HINDI_NEGATIVE_WORDS if w in tl)
            total = pos + neg
            scores.append((pos - neg) / total if total > 0 else 0.0)
        return scores


def finetune_muril_on_hindi_news(
    train_csv: str,
    output_dir: str = "models/muril_finetuned",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 2e-5,
) -> None:
    """
    Fine-tune MuRIL on Hindi financial sentiment data (3-class: neg/neu/pos).
    train_csv must have columns [text, label] with label in {0, 1, 2}.
    Uses gradient checkpointing and fp16 for RTX 3050 compatibility.
    """
    from transformers import (
        TrainingArguments, Trainer,
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding,
    )
    from datasets import Dataset
    import pandas as pd

    df = pd.read_csv(train_csv)
    tokenizer = AutoTokenizer.from_pretrained(MURIL_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MURIL_MODEL_ID, num_labels=3
    )
    model.gradient_checkpointing_enable()

    def tokenize(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=128)

    ds = Dataset.from_pandas(df[["text", "label"]])
    ds = ds.map(tokenize, batched=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        fp16=torch.cuda.is_available(),
        save_strategy="epoch",
        logging_steps=20,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[MuRIL] Fine-tuned model saved to {output_dir}")
