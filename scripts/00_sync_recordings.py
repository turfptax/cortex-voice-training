"""Step 0: Sync recordings from Cortex Pi and transcribe via Groq.

Pulls new WAV files from the Pi over SSH/SCP, then runs them through
Groq Whisper API to generate baseline transcriptions.

Usage:
    python 00_sync_recordings.py
    python 00_sync_recordings.py --pi-host 10.0.0.132 --pi-user turfptax
    python 00_sync_recordings.py --transcribe-only  # Skip SCP, just transcribe new files

Requirements:
    pip install groq
    SSH key access to Pi (or will prompt for password)

Config:
    Set GROQ_API_KEY environment variable or edit config/settings.json
"""
import os
import sys
import json
import glob
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
RAW_DIR = PROJECT_DIR / "raw_audio"
TRANS_DIR = PROJECT_DIR / "transcriptions"
CONFIG_DIR = PROJECT_DIR / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.json"

# Defaults
DEFAULT_SETTINGS = {
    "pi_host": "10.0.0.132",
    "pi_user": "turfptax",
    "pi_recordings_dir": "~/recordings",
    "groq_api_key": "",
    "base_whisper_model": "openai/whisper-small",
    "groq_model": "whisper-large-v3",
}


def load_settings():
    if SETTINGS_PATH.exists():
        with open(SETTINGS_PATH) as f:
            saved = json.load(f)
        # Merge with defaults
        settings = {**DEFAULT_SETTINGS, **saved}
    else:
        settings = DEFAULT_SETTINGS.copy()
    return settings


def save_settings(settings):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)


def sync_from_pi(settings):
    """Pull new WAV files from Pi via SCP."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    host = settings["pi_host"]
    user = settings["pi_user"]
    remote_dir = settings["pi_recordings_dir"]

    print(f"Syncing from {user}@{host}:{remote_dir}/ → {RAW_DIR}/")

    # Use rsync if available (only copies new files), fallback to scp
    try:
        result = subprocess.run(
            ["rsync", "-avz", "--progress",
             f"{user}@{host}:{remote_dir}/", str(RAW_DIR) + "/"],
            capture_output=False,
        )
        if result.returncode == 0:
            return True
    except FileNotFoundError:
        pass

    # Fallback to scp
    print("rsync not found, falling back to scp...")
    result = subprocess.run(
        ["scp", "-r", f"{user}@{host}:{remote_dir}/*.wav", str(RAW_DIR) + "/"],
        capture_output=False,
    )
    return result.returncode == 0


def transcribe_new_files(settings):
    """Transcribe any WAV files that don't have transcriptions yet."""
    try:
        from groq import Groq
    except ImportError:
        print("Groq not installed. Run: pip install groq")
        return

    api_key = settings.get("groq_api_key") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("No Groq API key. Set GROQ_API_KEY env var or add to config/settings.json")
        return

    TRANS_DIR.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(glob.glob(str(RAW_DIR / "*.wav")))
    new_files = []

    for wav_path in wav_files:
        stem = Path(wav_path).stem
        json_path = TRANS_DIR / f"{stem}.json"
        if not json_path.exists():
            new_files.append(wav_path)

    if not new_files:
        print("All files already transcribed.")
        return

    print(f"\n{len(new_files)} new files to transcribe")
    client = Groq(api_key=api_key)

    for wav_path in new_files:
        stem = Path(wav_path).stem
        size_mb = os.path.getsize(wav_path) / 1024 / 1024

        if size_mb > 25:
            print(f"  SKIP {stem}.wav ({size_mb:.1f}MB > 25MB Groq limit)")
            print(f"    Split first: ffmpeg -i {wav_path} -f segment -segment_time 600 -c copy {RAW_DIR}/{stem}_chunk_%03d.wav")
            continue

        print(f"  Transcribing {stem}.wav ({size_mb:.1f}MB)...", end=" ", flush=True)

        try:
            with open(wav_path, "rb") as f:
                result = client.audio.transcriptions.create(
                    file=(os.path.basename(wav_path), f),
                    model=settings.get("groq_model", "whisper-large-v3"),
                    response_format="verbose_json",
                    language="en",
                )

            # Save as JSON
            json_path = TRANS_DIR / f"{stem}.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result.model_dump(), f, indent=2)

            # Also save plain text
            txt_path = TRANS_DIR / f"{stem}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(result.text)

            print(f"OK ({len(result.text)} chars)")

        except Exception as e:
            print(f"ERROR: {e}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Sync and transcribe Cortex recordings")
    parser.add_argument("--pi-host", help="Pi hostname/IP")
    parser.add_argument("--pi-user", help="Pi username")
    parser.add_argument("--transcribe-only", action="store_true",
                       help="Skip sync, just transcribe new local files")
    parser.add_argument("--sync-only", action="store_true",
                       help="Only sync, don't transcribe")
    args = parser.parse_args()

    settings = load_settings()

    # Override with CLI args
    if args.pi_host:
        settings["pi_host"] = args.pi_host
    if args.pi_user:
        settings["pi_user"] = args.pi_user

    # Save settings for next time
    save_settings(settings)

    # Sync
    if not args.transcribe_only:
        success = sync_from_pi(settings)
        if not success:
            print("Sync failed. Check SSH access to Pi.")
            if not args.sync_only:
                print("Continuing with local files...")

    # Transcribe
    if not args.sync_only:
        transcribe_new_files(settings)

    # Summary
    wav_count = len(glob.glob(str(RAW_DIR / "*.wav")))
    trans_count = len(glob.glob(str(TRANS_DIR / "*.json")))
    print(f"\nStatus: {wav_count} recordings, {trans_count} transcribed")

    if trans_count > 0 and wav_count > 0:
        print(f"\nReady for next steps:")
        print(f"  1. Review transcriptions in {TRANS_DIR}/")
        print(f"  2. Fix errors → save corrections in {PROJECT_DIR / 'corrected'}/")
        print(f"  3. Run: python 01_prepare_dataset.py")


if __name__ == "__main__":
    main()
