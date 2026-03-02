"""Step 4: Export fine-tuned model for fast inference.

Converts the LoRA-merged Whisper model to CTranslate2 format for use
with faster-whisper. This gives 2-4x speedup on GPU and makes CPU
inference viable.

Usage:
    python 04_export_model.py
    python 04_export_model.py --quantize int8  # For Pi Zero deployment

Requirements:
    pip install ctranslate2 transformers peft torch

Outputs:
    ../models/whisper-cortex-ct2/       - CTranslate2 model (float16)
    ../models/whisper-cortex-ct2-int8/  - CTranslate2 model (int8, for Pi)
"""
import argparse
import sys
import shutil
from pathlib import Path

def check_deps():
    missing = []
    for pkg in ["ctranslate2", "transformers", "peft", "torch"]:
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
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel
import ctranslate2

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"
LORA_DIR = MODELS_DIR / "whisper-cortex-lora"


def merge_and_save_hf(base_model_name, lora_path, output_path):
    """Merge LoRA weights into base model and save as standard HF model."""
    print(f"Loading base model: {base_model_name}")
    model = WhisperForConditionalGeneration.from_pretrained(base_model_name)
    processor = WhisperProcessor.from_pretrained(base_model_name)

    print(f"Loading LoRA adapter: {lora_path}")
    model = PeftModel.from_pretrained(model, str(lora_path))

    print("Merging weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path))
    processor.save_pretrained(str(output_path))

    return output_path


def convert_to_ct2(hf_model_path, output_path, quantization="float16"):
    """Convert HF model to CTranslate2 format."""
    print(f"\nConverting to CTranslate2 ({quantization})...")
    output_path.mkdir(parents=True, exist_ok=True)

    converter = ctranslate2.converters.TransformersConverter(
        str(hf_model_path),
        copy_files=["tokenizer.json", "preprocessor_config.json"],
    )
    converter.convert(
        str(output_path),
        quantization=quantization,
        force=True,
    )
    print(f"CTranslate2 model saved: {output_path}")

    # Show model size
    total_size = sum(f.stat().st_size for f in output_path.rglob("*") if f.is_file())
    print(f"Model size: {total_size / 1e6:.0f} MB")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned Whisper model")
    parser.add_argument("--base-model", default="openai/whisper-small",
                       help="Base Whisper model name")
    parser.add_argument("--quantize", default="float16",
                       choices=["float16", "float32", "int8", "int8_float16"],
                       help="Quantization type (default: float16, use int8 for Pi)")
    parser.add_argument("--skip-ct2", action="store_true",
                       help="Only merge LoRA, skip CTranslate2 conversion")
    args = parser.parse_args()

    if not LORA_DIR.exists():
        print(f"LoRA model not found at {LORA_DIR}")
        print("Run 02_train_whisper.py first.")
        sys.exit(1)

    # Step 1: Merge LoRA into base model
    merged_dir = MODELS_DIR / "whisper-cortex-merged"
    merge_and_save_hf(args.base_model, LORA_DIR, merged_dir)

    if args.skip_ct2:
        print(f"\nDone! Merged HF model at: {merged_dir}")
        return

    # Step 2: Convert to CTranslate2
    ct2_dir = MODELS_DIR / f"whisper-cortex-ct2-{args.quantize}"
    convert_to_ct2(merged_dir, ct2_dir, args.quantize)

    # Step 3: Also create int8 for Pi deployment
    if args.quantize != "int8":
        print("\nAlso creating int8 version for Pi deployment...")
        ct2_int8_dir = MODELS_DIR / "whisper-cortex-ct2-int8"
        convert_to_ct2(merged_dir, ct2_int8_dir, "int8")

    # Cleanup merged HF model (it's large)
    print(f"\nCleaning up merged HF model...")
    shutil.rmtree(merged_dir)

    print(f"\nExport complete!")
    print(f"  GPU inference: {ct2_dir}")
    if args.quantize != "int8":
        print(f"  Pi deployment: {MODELS_DIR / 'whisper-cortex-ct2-int8'}")
    print(f"\nTest with faster-whisper:")
    print(f"  pip install faster-whisper")
    print(f"  python -c \"")
    print(f"    from faster_whisper import WhisperModel")
    print(f"    model = WhisperModel('{ct2_dir}', device='cuda', compute_type='float16')")
    print(f"    segments, info = model.transcribe('test.wav', language='en')")
    print(f"    print(' '.join(s.text for s in segments))\"")


if __name__ == "__main__":
    main()
