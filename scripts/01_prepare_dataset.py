"""Step 1: Prepare training dataset from Cortex recordings.

Takes raw WAV files + their JSON/TXT transcriptions, splits audio into
segment-sized clips, pairs each clip with its transcription text, and
saves as a Hugging Face Dataset ready for Whisper fine-tuning.

Usage:
    python 01_prepare_dataset.py

Expects:
    ../raw_audio/       - WAV files from the Cortex Pi
    ../transcriptions/  - Matching JSON transcriptions (word-level from Groq/Deepgram)
                          OR .txt files with plain text per segment
    ../corrected/       - (Optional) Hand-corrected .txt files override transcriptions

Outputs:
    ../dataset/         - Hugging Face dataset (arrow format) ready for training
"""
import os
import sys
import json
import glob
import re
from pathlib import Path

# Lazy imports - checked at runtime
def check_deps():
    missing = []
    try:
        import datasets
    except ImportError:
        missing.append("datasets")
    try:
        import soundfile
    except ImportError:
        missing.append("soundfile")
    try:
        import librosa
    except ImportError:
        missing.append("librosa")
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        sys.exit(1)

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
RAW_DIR = PROJECT_DIR / "raw_audio"
TRANS_DIR = PROJECT_DIR / "transcriptions"
CORRECTED_DIR = PROJECT_DIR / "corrected"
DATASET_DIR = PROJECT_DIR / "dataset"

# Audio config (must match Cortex recorder)
TARGET_SAMPLE_RATE = 16000

def load_transcription_json(json_path):
    """Load word-level JSON transcription (Groq/Deepgram format).

    Returns list of segments: [{start, end, text}, ...]
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    segments = []
    for seg in data.get("segments", []):
        words = seg.get("words", [])
        text = " ".join(w["text"] for w in words if w.get("type") == "word")
        start = seg.get("start", 0)
        duration = seg.get("duration", 0)
        end = start + duration

        if text.strip():
            segments.append({
                "start": start,
                "end": end,
                "text": text.strip(),
            })
    return segments


def load_transcription_txt(txt_path):
    """Load plain text or timestamped text transcription.

    Supports formats:
        [3.0s - 25.0s] Some text here
        OR
        Plain text (treated as single segment)
    """
    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Try timestamped format
    pattern = r'\[(\d+\.?\d*)s\s*-\s*(\d+\.?\d*)s\]\s*(.*?)(?=\[\d+\.?\d*s|$)'
    matches = re.findall(pattern, content, re.DOTALL)

    if matches:
        return [
            {"start": float(s), "end": float(e), "text": t.strip()}
            for s, e, t in matches if t.strip()
        ]

    # Plain text - treat as single segment
    if content.strip():
        return [{"start": 0, "end": 0, "text": content.strip()}]
    return []


def load_corrected_txt(txt_path):
    """Load hand-corrected transcription (same formats as above)."""
    return load_transcription_txt(txt_path)


def split_audio_by_segments(wav_path, segments, min_duration=1.0, max_duration=30.0):
    """Split a WAV file into clips based on segment timestamps.

    Returns list of dicts with audio arrays and text.
    Segments without timestamps get the full audio.
    """
    import librosa
    import numpy as np

    audio, sr = librosa.load(wav_path, sr=TARGET_SAMPLE_RATE, mono=True)

    clips = []
    for seg in segments:
        start_sec = seg["start"]
        end_sec = seg["end"]
        text = seg["text"]

        # If no valid timestamps, skip (can't align)
        if end_sec <= start_sec and start_sec == 0:
            # Full audio as single clip (only if it's the only segment)
            if len(segments) == 1:
                clips.append({"audio": audio, "sampling_rate": sr, "text": text})
            continue

        start_sample = int(start_sec * sr)
        end_sample = int(end_sec * sr)

        # Bounds check
        start_sample = max(0, start_sample)
        end_sample = min(len(audio), end_sample)

        clip = audio[start_sample:end_sample]
        duration = len(clip) / sr

        # Filter by duration
        if duration < min_duration:
            continue

        # Split long clips into chunks (Whisper max is 30s)
        if duration > max_duration:
            # Simple split at max_duration boundaries
            for i in range(0, len(clip), int(max_duration * sr)):
                chunk = clip[i:i + int(max_duration * sr)]
                if len(chunk) / sr >= min_duration:
                    # For split chunks, we use the full text (not ideal but functional)
                    clips.append({"audio": chunk, "sampling_rate": sr, "text": text})
        else:
            clips.append({"audio": clip, "sampling_rate": sr, "text": text})

    return clips


def find_transcription(wav_stem):
    """Find the best transcription file for a given WAV stem.

    Priority: corrected > transcription JSON > transcription TXT
    """
    # Check corrected first
    for ext in [".txt", ".json"]:
        path = CORRECTED_DIR / f"{wav_stem}{ext}"
        if path.exists():
            if ext == ".json":
                return load_transcription_json(path), "corrected"
            return load_corrected_txt(path), "corrected"

    # Then transcriptions
    for ext in [".json", ".txt"]:
        path = TRANS_DIR / f"{wav_stem}{ext}"
        if path.exists():
            if ext == ".json":
                return load_transcription_json(path), "auto"
            return load_transcription_txt(path), "auto"

    return None, None


def main():
    check_deps()

    from datasets import Dataset, Audio

    # Find all WAV files
    wav_files = sorted(glob.glob(str(RAW_DIR / "*.wav")))

    if not wav_files:
        print(f"No WAV files found in {RAW_DIR}")
        print(f"Copy your Cortex recordings there first:")
        print(f"  scp turfptax@10.0.0.132:~/recordings/*.wav {RAW_DIR}/")
        sys.exit(1)

    print(f"Found {len(wav_files)} WAV files")

    all_clips = []
    stats = {"total_wav": 0, "with_transcript": 0, "clips": 0, "skipped": 0}

    for wav_path in wav_files:
        wav_stem = Path(wav_path).stem
        stats["total_wav"] += 1

        segments, source = find_transcription(wav_stem)

        if segments is None:
            print(f"  SKIP {wav_stem}.wav — no transcription found")
            stats["skipped"] += 1
            continue

        print(f"  {wav_stem}.wav — {len(segments)} segments ({source})")
        stats["with_transcript"] += 1

        clips = split_audio_by_segments(wav_path, segments)

        for clip in clips:
            all_clips.append({
                "audio": {"array": clip["audio"], "sampling_rate": clip["sampling_rate"]},
                "text": clip["text"],
                "source_file": wav_stem,
            })

        stats["clips"] += len(clips)
        print(f"    → {len(clips)} training clips")

    if not all_clips:
        print("\nNo training clips generated. Check that transcriptions match WAV filenames.")
        sys.exit(1)

    # Build Hugging Face dataset
    print(f"\nBuilding dataset: {stats['clips']} clips from {stats['with_transcript']} files")

    ds = Dataset.from_dict({
        "audio": [c["audio"] for c in all_clips],
        "text": [c["text"] for c in all_clips],
        "source_file": [c["source_file"] for c in all_clips],
    })
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE))

    # Train/validation split (90/10)
    ds = ds.train_test_split(test_size=0.1, seed=42)

    # Save
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(DATASET_DIR))

    print(f"\nDataset saved to {DATASET_DIR}")
    print(f"  Train: {len(ds['train'])} clips")
    print(f"  Validation: {len(ds['test'])} clips")
    print(f"\nStats:")
    print(f"  WAV files: {stats['total_wav']}")
    print(f"  With transcriptions: {stats['with_transcript']}")
    print(f"  Skipped (no transcript): {stats['skipped']}")
    print(f"  Total training clips: {stats['clips']}")


if __name__ == "__main__":
    main()
