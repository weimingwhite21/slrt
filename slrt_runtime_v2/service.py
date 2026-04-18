from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common_v1.bridge_paths import SOURCE_TWOSTREAM_DIR, ensure_backup_imports

ensure_backup_imports()

from gui_inference import InferenceArtifacts, TwoStreamSLTService  # type: ignore


@dataclass
class SLRTRequest:
    mode: str
    source: str


class SLRTRuntimeService:
    def __init__(self) -> None:
        self.project_root = str(SOURCE_TWOSTREAM_DIR)
        self.backend = TwoStreamSLTService(project_root=self.project_root)

    def run_image(self, image_path: str) -> InferenceArtifacts:
        return self.backend.run_on_image(image_path)

    def run_image_sequence(self, image_paths: Iterable[str]) -> InferenceArtifacts:
        return self.backend.run_on_image_sequence(list(image_paths))

    def run_image_folder(self, folder_path: str) -> InferenceArtifacts:
        return self.backend.run_on_image_folder(folder_path)

    def run_video(self, video_path: str) -> InferenceArtifacts:
        return self.backend.run_on_video(video_path)

    def run_camera(self) -> InferenceArtifacts:
        if hasattr(self.backend, "run_on_camera"):
            return self.backend.run_on_camera()
        if hasattr(self.backend, "run_on_camera_clip"):
            return self.backend.run_on_camera_clip()
        raise RuntimeError("TwoStream backend has no camera entry (run_on_camera / run_on_camera_clip).")
