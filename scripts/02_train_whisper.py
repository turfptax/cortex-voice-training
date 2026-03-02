"""Step 2: Fine-tune Whisper on your voice using LoRA.

Uses PEFT (Parameter-Efficient Fine-Tuning) with LoRA adapters so you only
train ~1-5% of the model parameters. Fast, low VRAM, and the adapter is tiny
(~10-50MB) so you can keep multiple versions.

Usage:
    python 02_train_whisper.py [--base-model openai/whisper-small] [--epochs 3]

Requirements:
    pip install torch transformers datasets peft accelerate soundfile librosa

Outputs:
    ../models/whisper-cortex-lora/  - LoRA adapter weights
    ../models/whisper-cortex-lora/training_log.json - Training metrics
"""
import argparse
import json
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Union

def check_deps():
    missing = []
    for pkg in ["torch", "transformers", "datasets", "peft", "accelerate"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Missing: {', '.join(missing)}")
        print(f"Install: pip install {' '.join(missing)}")
        sys.exit(1)

check_deps()

import torch
import numpy as np
from datasets import load_from_disk
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODELS_DIR = PROJECT_DIR / "models"

# Whisper language config
LANGUAGE = "english"
TASK = "transcribe"


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Custom data collator for Whisper fine-tuning."""
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Split inputs and labels
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 to ignore in loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if it was appended
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset(batch, processor):
    """Process a single example: extract features and tokenize text."""
    audio = batch["audio"]

    # Compute log-Mel input features
    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
    ).input_features[0]

    # Encode target text
    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Whisper with LoRA")
    parser.add_argument("--base-model", default="openai/whisper-small",
                       help="Base Whisper model (default: openai/whisper-small)")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=8,
                       help="Per-device batch size (default: 8, reduce if OOM)")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                       help="Learning rate for LoRA (default: 1e-3)")
    parser.add_argument("--lora-rank", type=int, default=32,
                       help="LoRA rank (default: 32, higher = more capacity)")
    parser.add_argument("--lora-alpha", type=int, default=64,
                       help="LoRA alpha (default: 64)")
    parser.add_argument("--gradient-accumulation", type=int, default=1,
                       help="Gradient accumulation steps (default: 1)")
    parser.add_argument("--fp16", action="store_true", default=True,
                       help="Use FP16 mixed precision (default: True)")
    args = parser.parse_args()

    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: No GPU detected. Training will be very slow.")
        args.fp16 = False

    # Load dataset
    print(f"\nLoading dataset from {DATASET_DIR}")
    if not DATASET_DIR.exists():
        print("Dataset not found. Run 01_prepare_dataset.py first.")
        sys.exit(1)

    ds = load_from_disk(str(DATASET_DIR))
    print(f"  Train: {len(ds['train'])} samples")
    print(f"  Validation: {len(ds['test'])} samples")

    # Load model and processor
    print(f"\nLoading base model: {args.base_model}")
    processor = WhisperProcessor.from_pretrained(
        args.base_model, language=LANGUAGE, task=TASK
    )
    model = WhisperForConditionalGeneration.from_pretrained(args.base_model)

    # Configure model for fine-tuning
    model.generation_config.language = LANGUAGE
    model.generation_config.task = TASK
    model.generation_config.forced_decoder_ids = None

    # Apply LoRA
    print(f"\nApplying LoRA (rank={args.lora_rank}, alpha={args.lora_alpha})")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],  # Attention layers
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Preprocess dataset
    print("\nPreprocessing audio features...")
    ds_processed = ds.map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=ds["train"].column_names,
        num_proc=1,  # Audio processing isn't always safe to parallelize
    )

    # Data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # Output directory
    output_dir = MODELS_DIR / "whisper-cortex-lora"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=50,
        num_train_epochs=args.epochs,
        fp16=args.fp16,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        report_to="none",  # No wandb/tensorboard needed
        push_to_hub=False,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=2,
    )

    # Trainer
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=ds_processed["train"],
        eval_dataset=ds_processed["test"],
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )

    # Train
    print(f"\nStarting training: {args.epochs} epochs, batch_size={args.batch_size}")
    print(f"Output: {output_dir}\n")

    result = trainer.train()

    # Save final model
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))

    # Save training log
    log = {
        "base_model": args.base_model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "train_samples": len(ds["train"]),
        "val_samples": len(ds["test"]),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "final_loss": result.training_loss,
        "total_steps": result.global_step,
    }
    with open(output_dir / "training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"\nTraining complete!")
    print(f"  Final loss: {result.training_loss:.4f}")
    print(f"  Model saved: {output_dir}")
    print(f"\nNext: run 03_inference.py to test your fine-tuned model")


if __name__ == "__main__":
    main()
