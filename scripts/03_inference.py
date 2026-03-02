"""Step 3: Run inference with your fine-tuned Whisper model.

Transcribes audio files using the LoRA-adapted model. Can also compare
output against the base model to measure improvement.

Usage:
    python 03_inference.py audio.wav
    python 03_inference.py audio.wav --compare     # Compare base vs fine-tuned
    python 03_inference.py *.wav --output results/  # Batch transcribe

Requirements:
    pip install torch transformers peft soundfile librosa
"""
import argparse
import sys
import time
import json
import glob
from pathlib import Path

def check_deps():
    missing = []
    for pkg in ["torch", "transformers", "peft", "librosa"]:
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
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"
LORA_DIR = MODELS_DIR / "whisper-cortex-lora"


def load_model(base_model_name, lora_path=None):
    """Load Whisper model, optionally with LoRA adapter."""
    processor = WhisperProcessor.from_pretrained(
        base_model_name, language="english", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(base_model_name)

    if lora_path and Path(lora_path).exists():
        print(f"Loading LoRA adapter from {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()  # Merge for faster inference

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    return model, processor, device


def transcribe(audio_path, model, processor, device):
    """Transcribe a single audio file."""
    # Load and resample audio
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    duration = len(audio) / sr

    # Process
    input_features = processor.feature_extractor(
        audio, sampling_rate=16000, return_tensors="pt"
    ).input_features.to(device)

    # Generate
    start_time = time.time()
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            max_length=448,
            num_beams=5,
            language="english",
            task="transcribe",
        )
    elapsed = time.time() - start_time

    # Decode
    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

    return {
        "text": text.strip(),
        "duration_sec": duration,
        "inference_sec": elapsed,
        "realtime_factor": elapsed / duration if duration > 0 else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Transcribe with fine-tuned Whisper")
    parser.add_argument("audio", nargs="+", help="WAV file(s) to transcribe")
    parser.add_argument("--base-model", default="openai/whisper-small",
                       help="Base Whisper model name")
    parser.add_argument("--compare", action="store_true",
                       help="Compare base vs fine-tuned output")
    parser.add_argument("--output", type=str, default=None,
                       help="Output directory for transcription files")
    parser.add_argument("--no-lora", action="store_true",
                       help="Use base model only (skip LoRA)")
    args = parser.parse_args()

    # Expand globs on Windows
    audio_files = []
    for pattern in args.audio:
        expanded = glob.glob(pattern)
        audio_files.extend(expanded if expanded else [pattern])

    # Check LoRA model exists
    lora_path = None if args.no_lora else LORA_DIR
    if lora_path and not lora_path.exists():
        print(f"LoRA model not found at {lora_path}")
        print("Run 02_train_whisper.py first, or use --no-lora for base model")
        if not args.compare:
            sys.exit(1)
        lora_path = None

    # Load fine-tuned model
    print(f"Loading model: {args.base_model}" + (f" + LoRA" if lora_path else ""))
    model, processor, device = load_model(args.base_model, lora_path)
    print(f"Device: {device}")

    # Optionally load base model for comparison
    base_model = None
    if args.compare and lora_path:
        print(f"Loading base model for comparison...")
        base_model, _, _ = load_model(args.base_model, None)

    # Output dir
    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)

    # Transcribe
    results = []
    for audio_path in audio_files:
        if not Path(audio_path).exists():
            print(f"File not found: {audio_path}")
            continue

        print(f"\n{'='*60}")
        print(f"File: {Path(audio_path).name}")

        result = transcribe(audio_path, model, processor, device)
        print(f"Duration: {result['duration_sec']:.1f}s | "
              f"Inference: {result['inference_sec']:.1f}s | "
              f"RTF: {result['realtime_factor']:.2f}x")
        print(f"\nFine-tuned: {result['text']}")

        if base_model:
            base_result = transcribe(audio_path, base_model, processor, device)
            print(f"Base model: {base_result['text']}")
            result["base_text"] = base_result["text"]

        results.append({"file": str(audio_path), **result})

        # Save individual transcription
        if args.output:
            stem = Path(audio_path).stem
            txt_path = Path(args.output) / f"{stem}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(result["text"])
            print(f"Saved: {txt_path}")

    # Save full results JSON
    if args.output and results:
        json_path = Path(args.output) / "results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nFull results: {json_path}")

    # Summary
    if len(results) > 1:
        total_dur = sum(r["duration_sec"] for r in results)
        total_inf = sum(r["inference_sec"] for r in results)
        print(f"\n{'='*60}")
        print(f"Total: {len(results)} files, {total_dur:.0f}s audio, "
              f"{total_inf:.0f}s inference ({total_inf/total_dur:.2f}x realtime)")


if __name__ == "__main__":
    main()
