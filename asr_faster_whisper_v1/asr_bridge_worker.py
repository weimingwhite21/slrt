from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False))


def transcribe_with_faster_whisper(audio_path: str, model_size: str, language: str) -> dict:
    from faster_whisper import WhisperModel  # type: ignore

    model = WhisperModel(model_size, device="auto", compute_type="int8")
    segments, info = model.transcribe(audio_path, language=language, vad_filter=True)
    text = "".join(segment.text for segment in segments).strip()
    return {
        "engine": "faster-whisper (external)",
        "text": text,
        "notes": [f"Detected language: {getattr(info, 'language', language)}"],
    }


def transcribe_with_openai_whisper(audio_path: str, model_size: str, language: str) -> dict:
    import whisper  # type: ignore

    model = whisper.load_model(model_size)
    result = model.transcribe(audio_path, language=language)
    text = str(result.get("text", "")).strip()
    return {
        "engine": "openai-whisper (external)",
        "text": text,
        "notes": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ASR bridge worker")
    parser.add_argument("--audio", required=True, help="audio file path")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--model-size", default="small")
    args = parser.parse_args()

    audio_path = str(Path(args.audio).resolve())
    if not Path(audio_path).exists():
        _print_json({"ok": False, "error": f"Audio file not found: {audio_path}"})
        return 2

    errors: list[str] = []
    try:
        payload = transcribe_with_faster_whisper(audio_path, args.model_size, args.language)
        _print_json(payload)
        return 0
    except Exception as exc:
        errors.append(f"faster-whisper failed: {exc.__class__.__name__}: {exc}")

    try:
        payload = transcribe_with_openai_whisper(audio_path, args.model_size, args.language)
        _print_json(payload)
        return 0
    except Exception as exc:
        errors.append(f"openai-whisper failed: {exc.__class__.__name__}: {exc}")

    _print_json({"ok": False, "error": " | ".join(errors)})
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
