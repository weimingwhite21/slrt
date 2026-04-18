from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@dataclass
class ASRResult:
    text: str
    engine: str
    notes: List[str]


class ASRService:
    """
    ASR backend priority:
    1) faster-whisper in current env
    2) openai-whisper in current env
    3) SpeechRecognition in current env (online)
    4) external bridge Python (recommended: py310 env)
    """

    def __init__(self, model_size: str = "small") -> None:
        self.model_size = model_size
        self._engine = None
        self._backend = None
        self._backend_errors: List[str] = []
        self._bridge_python = self._resolve_bridge_python()
        self._bridge_script = Path(__file__).resolve().parent / "asr_bridge_worker.py"

    @staticmethod
    def _format_exception(exc: Exception) -> str:
        return f"{exc.__class__.__name__}: {exc}"

    @staticmethod
    def _strip_ansi(text: str) -> str:
        # Remove ANSI escape sequences such as '\x1b[0m'
        return re.sub(r"\x1B\[[0-?]*[ -/]*[@-~]", "", text)

    def _parse_bridge_json(self, stdout_text: str, stderr_text: str) -> dict:
        cleaned = self._strip_ansi(stdout_text or "").strip()
        if not cleaned:
            raise RuntimeError(f"External ASR bridge returned empty stdout. stderr={stderr_text!r}")

        try:
            return json.loads(cleaned)
        except Exception:
            # Fallback: extract the first JSON object from mixed logs
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except Exception:
                    pass
            raise RuntimeError(
                "External ASR bridge returned invalid JSON.\n"
                f"stdout={stdout_text!r}\nstderr={stderr_text!r}"
            )

    @staticmethod
    def _resolve_bridge_python() -> str | None:
        # Highest priority: explicit env var
        env_path = os.environ.get("SIGN_BRIDGE_ASR_PYTHON", "").strip()
        if env_path:
            return env_path

        # Common local default path (can be adjusted by user via env var)
        default_path = r"C:\Users\34485\anaconda3\envs\sign_bridge_py310\python.exe"
        if Path(default_path).exists():
            return default_path
        return None

    def _load_backend(self) -> str:
        if self._engine is not None:
            return self._engine

        self._backend_errors = []

        try:
            from faster_whisper import WhisperModel  # type: ignore

            self._backend = WhisperModel(self.model_size, device="auto", compute_type="int8")
            self._engine = "faster-whisper"
            return self._engine
        except Exception as exc:
            self._backend_errors.append(f"faster-whisper load failed -> {self._format_exception(exc)}")

        try:
            import whisper  # type: ignore

            if not hasattr(whisper, "load_model"):
                raise RuntimeError(
                    "Detected `whisper` module without `load_model`. "
                    "You likely installed the wrong package named `whisper`. "
                    "Please uninstall `whisper` and install `openai-whisper`."
                )

            model_root = ROOT_DIR / "outputs" / "asr_models"
            model_root.mkdir(parents=True, exist_ok=True)
            self._backend = whisper.load_model(self.model_size, download_root=str(model_root))
            self._engine = "openai-whisper"
            return self._engine
        except SyntaxError as exc:
            self._backend_errors.append(
                "openai-whisper load failed -> "
                + self._format_exception(exc)
                + " (likely Python 3.7 incompatible syntax; openai-whisper commonly needs Python >=3.8)"
            )
        except Exception as exc:
            self._backend_errors.append(f"openai-whisper load failed -> {self._format_exception(exc)}")

        try:
            import speech_recognition as sr  # type: ignore

            self._backend = sr.Recognizer()
            self._engine = "speech_recognition_google"
            return self._engine
        except Exception as exc:
            self._backend_errors.append(f"SpeechRecognition load failed -> {self._format_exception(exc)}")

        if self._bridge_python and self._bridge_script.exists():
            self._engine = "external_py_bridge"
            return self._engine

        bridge_hint = (
            "External ASR bridge unavailable -> set SIGN_BRIDGE_ASR_PYTHON to your py310 python.exe path "
            f"and ensure worker script exists: {self._bridge_script}"
        )
        self._backend_errors.append(bridge_hint)
        raise RuntimeError("No ASR backend could be loaded.\n- " + "\n- ".join(self._backend_errors))

    def _transcribe_with_external_bridge(self, audio_path: str, language: str) -> ASRResult:
        if not self._bridge_python:
            raise RuntimeError("External ASR bridge python path is not configured.")
        if not self._bridge_script.exists():
            raise RuntimeError(f"External ASR bridge script not found: {self._bridge_script}")

        cmd = [
            self._bridge_python,
            str(self._bridge_script),
            "--audio",
            audio_path,
            "--language",
            language,
            "--model-size",
            self.model_size,
        ]

        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to start external ASR bridge: {self._format_exception(exc)}") from exc

        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()
            stdout = (completed.stdout or "").strip()
            detail = stderr or stdout or "unknown error"
            raise RuntimeError(f"External ASR bridge failed (code={completed.returncode}): {detail}")

        payload = self._parse_bridge_json(completed.stdout or "", completed.stderr or "")

        text = str(payload.get("text", "")).strip()
        engine = str(payload.get("engine", "external_py_bridge"))
        notes = payload.get("notes", [])
        if not isinstance(notes, list):
            notes = [str(notes)]
        notes = [str(n) for n in notes]
        notes.append(f"Bridge python: {self._bridge_python}")
        return ASRResult(text=text, engine=engine, notes=notes)

    def transcribe_file(self, audio_path: str, language: str = "zh") -> ASRResult:
        engine = self._load_backend()
        notes = [f"ASR engine: {engine}", f"Model size: {self.model_size}"]

        if engine == "faster-whisper":
            segments, info = self._backend.transcribe(audio_path, language=language, vad_filter=True)
            text = "".join(segment.text for segment in segments).strip()
            notes.append(f"Detected language: {getattr(info, 'language', language)}")
            return ASRResult(text=text, engine=engine, notes=notes)

        if engine == "speech_recognition_google":
            try:
                import speech_recognition as sr  # type: ignore

                with sr.AudioFile(audio_path) as source:
                    audio_data = self._backend.record(source)
                text = self._backend.recognize_google(audio_data, language="zh-CN").strip()
                notes.append("Backend note: online recognition via Google Web Speech API")
                return ASRResult(text=text, engine=engine, notes=notes)
            except Exception as exc:
                raise RuntimeError(
                    "SpeechRecognition transcription failed. "
                    "Please ensure internet access and valid WAV/FLAC audio.\n"
                    f"Detail: {self._format_exception(exc)}"
                ) from exc

        if engine == "external_py_bridge":
            return self._transcribe_with_external_bridge(audio_path, language)

        try:
            result = self._backend.transcribe(audio_path, language=language)
            text = str(result.get("text", "")).strip()
            return ASRResult(text=text, engine=engine, notes=notes)
        except Exception as exc:
            raise RuntimeError(
                "openai-whisper transcription failed. "
                "If error mentions ffmpeg, please install ffmpeg and add it to PATH.\n"
                f"Detail: {self._format_exception(exc)}"
            ) from exc
