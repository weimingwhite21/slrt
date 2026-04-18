from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

SLRT_BACKUP_FOLDER = "SLRT_v1"
SLRT_RUNTIME_FOLDER = "slrt_runtime_v2"
ASR_FOLDER = "asr_faster_whisper_v1"
TTS_FOLDER = "tts_edge_v1"
SIGN_MATCH_FOLDER = "text_to_sign_match_v1"
COMMON_FOLDER = "common_v1"
ASSET_FOLDER = "bridge_assets_v1"

SLRT_BACKUP_DIR = ROOT_DIR / SLRT_BACKUP_FOLDER
SLRT_RUNTIME_DIR = ROOT_DIR / SLRT_RUNTIME_FOLDER
ASR_DIR = ROOT_DIR / ASR_FOLDER
TTS_DIR = ROOT_DIR / TTS_FOLDER
SIGN_MATCH_DIR = ROOT_DIR / SIGN_MATCH_FOLDER
ASSET_DIR = ROOT_DIR / ASSET_FOLDER

SOURCE_TWOSTREAM_DIR = Path(r"D:\Erenshkigal\SLRT-main\TwoStreamNetwork")
CSL_DAILY_DIR = SOURCE_TWOSTREAM_DIR / "data" / "csl-daily"
CSL_DAILY_FRAMES_DIR = CSL_DAILY_DIR / "sentence" / "sentence_frames-512x512"
BRIDGE_OUTPUT_DIR = ROOT_DIR / "outputs"
BRIDGE_OUTPUT_DIR.mkdir(exist_ok=True)


def add_path(path: Path) -> None:
    resolved = str(path.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


def ensure_backup_imports() -> None:
    add_path(SLRT_BACKUP_DIR)
    add_path(SOURCE_TWOSTREAM_DIR)
