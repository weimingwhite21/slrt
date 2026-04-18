from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import winsound
from dataclasses import dataclass
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common_v1.bridge_paths import BRIDGE_OUTPUT_DIR


@dataclass
class TTSResult:
    audio_path: str
    engine: str
    notes: List[str]


class TTSService:
    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural") -> None:
        self.voice = voice

    def synthesize(self, text: str, stem: str = "bridge_tts") -> TTSResult:
        if not text.strip():
            raise ValueError("TTS 输入文本为空。")

        try:
            import edge_tts  # type: ignore

            output_path = BRIDGE_OUTPUT_DIR / f"{stem}.mp3"

            async def _save() -> None:
                communicator = edge_tts.Communicate(text=text, voice=self.voice)
                await communicator.save(str(output_path))

            asyncio.run(_save())
            return TTSResult(
                audio_path=str(output_path),
                engine="edge-tts",
                notes=[f"语音音色: {self.voice}", f"输出文件: {output_path.name}"],
            )
        except Exception:
            try:
                import pyttsx3  # type: ignore

                output_path = BRIDGE_OUTPUT_DIR / f"{stem}.wav"
                engine = pyttsx3.init()
                engine.save_to_file(text, str(output_path))
                engine.runAndWait()
                return TTSResult(
                    audio_path=str(output_path),
                    engine="pyttsx3",
                    notes=["已回退到本地离线 TTS。"],
                )
            except Exception:
                try:
                    output_path = BRIDGE_OUTPUT_DIR / f"{stem}.wav"
                    escaped_text = text.replace("'", "''")
                    escaped_path = str(output_path).replace("'", "''")
                    script = (
                        "Add-Type -AssemblyName System.Speech; "
                        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$synth.SetOutputToWaveFile('{escaped_path}'); "
                        f"$synth.Speak('{escaped_text}'); "
                        "$synth.Dispose();"
                    )
                    subprocess.run(
                        ["powershell", "-NoProfile", "-Command", script],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    return TTSResult(
                        audio_path=str(output_path),
                        engine="powershell-sapi",
                        notes=["已使用 Windows 自带语音引擎导出 WAV 音频。"],
                    )
                except Exception as exc:
                    raise RuntimeError("当前环境未安装可用的 TTS 后端。可安装 `edge-tts`、`pyttsx3`，或使用 Windows 自带语音引擎。") from exc

    def play_audio_file(self, audio_path: str) -> List[str]:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到音频文件: {audio_path}")

        notes: List[str] = []
        if path.suffix.lower() == ".wav":
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            notes.append("已使用 winsound 异步播放 WAV 音频。")
            return notes

        try:
            os.startfile(str(path))
            notes.append("已调用系统默认播放器打开音频文件。")
        except Exception as exc:
            raise RuntimeError(f"未能自动播放音频文件: {exc}") from exc
        return notes

    def speak_text(self, text: str) -> TTSResult:
        if not text.strip():
            raise ValueError("TTS（语音合成）输入文本为空。")

        result = self.synthesize(text=text, stem="live_tts")
        result.notes.extend(self.play_audio_file(result.audio_path))
        return result
