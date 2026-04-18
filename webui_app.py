from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
for module_folder in ("common_v1", "slrt_runtime_v2", "asr_faster_whisper_v1", "tts_edge_v1", "text_to_sign_match_v1"):
    module_path = ROOT_DIR / module_folder
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from asr_faster_whisper_v1.service import ASRService
from common_v1.bridge_paths import BRIDGE_OUTPUT_DIR
from slrt_runtime_v2.service import SLRTRuntimeService
from text_to_sign_match_v1.service import SignMatchService
from tts_edge_v1.service import TTSService


slrt_service = SLRTRuntimeService()
asr_service = ASRService()
tts_service = TTSService()
sign_match_service = SignMatchService()


def _coerce_path(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        return str(value)
    if isinstance(value, dict):
        for key in ("video", "path", "name", "audio"):
            if key in value and value[key]:
                return str(value[key])
        for item in value.values():
            path = _coerce_path(item)
            if path:
                return path
        return None
    if isinstance(value, (list, tuple)) and value:
        return _coerce_path(value[0])
    if hasattr(value, "name"):
        return str(value.name)
    return None


def _coerce_path_list(values: Any) -> list[str]:
    if not values:
        return []
    if isinstance(values, (list, tuple)):
        out: list[str] = []
        for item in values:
            path = _coerce_path(item)
            if path:
                out.append(path)
        return out
    single = _coerce_path(values)
    return [single] if single else []


def _bgr_to_rgb(frame_bgr):
    if frame_bgr is None:
        return None
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _build_preview_video(frame_paths: list[Path], stem: str) -> str | None:
    valid_paths = [path for path in frame_paths if path.exists()]
    if not valid_paths:
        return None
    first = cv2.imread(str(valid_paths[0]))
    if first is None:
        return None
    height, width = first.shape[:2]
    output_path = BRIDGE_OUTPUT_DIR / f"{stem}_{uuid.uuid4().hex[:8]}.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (width, height))
    for path in valid_paths[:220]:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        writer.write(frame)
    writer.release()
    return str(output_path)


def run_sign_video(video_file, output_audio: bool):
    try:
        video_path = _coerce_path(video_file)
        if not video_path:
            return None, None, "请先上传手语视频。", None, "未执行。"
        artifacts = slrt_service.run_video(video_path)
        audio_path = None
        tts_line = "TTS（语音合成）未启用。"
        if output_audio and artifacts.translation_text:
            tts_result = tts_service.synthesize(artifacts.translation_text, stem="web_live_tts")
            audio_path = tts_result.audio_path
            tts_line = f"TTS（语音合成）音频已生成：{audio_path}"
        result_lines = [
            f"Gloss（手语词序）: {artifacts.gloss_text or '(空)'}",
            f"翻译文本: {artifacts.translation_text or '(空)'}",
            "",
            "分支翻译结果:",
        ]
        result_lines.extend(f"[{name}] {value}" for name, value in artifacts.stream_translations.items())
        result_lines.extend(["", tts_line, "", "运行说明:"])
        result_lines.extend(f"- {note}" for note in artifacts.notes)
        return _bgr_to_rgb(artifacts.source_preview_bgr), _bgr_to_rgb(artifacts.gesture_preview_bgr), "\n".join(result_lines), audio_path, "模式一处理完成。"
    except Exception as exc:
        return None, None, f"模式一处理失败：{exc}", None, "执行失败。"


def run_sign_images(files, output_audio: bool):
    try:
        image_paths = _coerce_path_list(files)
        if not image_paths:
            return None, None, None, "请先上传图片序列。", None, "未执行。"
        artifacts = slrt_service.run_image_sequence(image_paths)
        preview_video = _build_preview_video([Path(path) for path in image_paths], "web_sign_sequence")
        audio_path = None
        tts_line = "TTS（语音合成）未启用。"
        if output_audio and artifacts.translation_text:
            tts_result = tts_service.synthesize(artifacts.translation_text, stem="web_live_tts")
            audio_path = tts_result.audio_path
            tts_line = f"TTS（语音合成）音频已生成：{audio_path}"
        result_lines = [
            f"Gloss（手语词序）: {artifacts.gloss_text or '(空)'}",
            f"翻译文本: {artifacts.translation_text or '(空)'}",
            "",
            "分支翻译结果:",
        ]
        result_lines.extend(f"[{name}] {value}" for name, value in artifacts.stream_translations.items())
        result_lines.extend(["", tts_line, "", "运行说明:"])
        result_lines.extend(f"- {note}" for note in artifacts.notes)
        return preview_video, _bgr_to_rgb(artifacts.source_preview_bgr), _bgr_to_rgb(artifacts.gesture_preview_bgr), "\n".join(result_lines), audio_path, "模式一图片序列处理完成。"
    except Exception as exc:
        return None, None, None, f"模式一图片序列处理失败：{exc}", None, "执行失败。"


def run_speech_to_sign(audio_file, text_input: str):
    try:
        notes: list[str] = []
        text = (text_input or "").strip()
        audio_path = _coerce_path(audio_file)
        if audio_path:
            asr_result = asr_service.transcribe_file(audio_path)
            text = asr_result.text
            notes.extend(asr_result.notes)
        elif not text:
            return "", "请先上传语音或输入文本。", None, [], "未执行。"
        else:
            notes.append("直接使用文本输入进行手语样本匹配。")

        matches = sign_match_service.search(text)
        if not matches:
            return text, "未找到可用的手语样本。", None, [], "模式二未找到匹配样本。"

        best = matches[0]
        frame_paths = sorted(Path(best.frame_dir).glob("*.jpg"))
        preview_video = _build_preview_video(frame_paths, "web_match_sequence")
        gallery = [str(path) for path in frame_paths[:12]]
        lines = [
            f"文本内容: {text or '(空)'}",
            "",
            "执行日志:",
        ]
        lines.extend(f"- {note}" for note in notes)
        lines.extend(
            [
                "",
                f"最佳匹配文本: {best.text}",
                f"最佳匹配 Gloss（手语词序）: {best.gloss}",
                f"样本编号: {best.sample_name}",
                f"匹配分数: {best.score:.3f}",
                f"样本来源: {best.split}",
            ]
        )
        return text, "\n".join(lines), preview_video, gallery, "模式二处理完成。"
    except Exception as exc:
        return "", f"模式二处理失败：{exc}", None, [], "执行失败。"


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Sign Speech Bridge WebUI") as demo:
        gr.Markdown(
            """
            # Sign Speech Bridge WebUI
            浏览器版双向交流界面
            - 模式一：手语视频/图片序列 -> SLRT（手语识别与翻译）-> 文本/TTS（语音合成）
            - 模式二：语音/文本 -> ASR（语音识别）-> 手语样本逐帧播放
            """
        )

        with gr.Tab("模式一：听障人士 -> 健听人士"):
            with gr.Row():
                sign_video = gr.Video(label="手语视频输入")
                sign_source = gr.Image(label="原始输入预览", type="pil", height=420)
                sign_gesture = gr.Image(label="关键点可视化预览", type="pil", height=420)
            sign_audio_toggle = gr.Checkbox(label="输出语音（TTS，语音合成）", value=True)
            sign_video_btn = gr.Button("处理手语视频")
            sign_result = gr.Textbox(label="识别与输出", lines=14)
            sign_audio = gr.Audio(label="语音输出", type="filepath")
            sign_status = gr.Textbox(label="状态")
            sign_video_btn.click(
                run_sign_video,
                inputs=[sign_video, sign_audio_toggle],
                outputs=[sign_source, sign_gesture, sign_result, sign_audio, sign_status],
            )

            gr.Markdown("## 图片序列输入")
            sign_images = gr.File(label="上传图片序列", file_count="multiple", file_types=["image"])
            sign_sequence_btn = gr.Button("处理图片序列")
            sign_sequence_preview = gr.Video(label="图片序列逐帧播放预览")
            sign_sequence_source = gr.Image(label="原始输入预览", type="pil", height=420)
            sign_sequence_gesture = gr.Image(label="关键点可视化预览", type="pil", height=420)
            sign_sequence_result = gr.Textbox(label="识别与输出", lines=14)
            sign_sequence_audio = gr.Audio(label="语音输出", type="filepath")
            sign_sequence_status = gr.Textbox(label="状态")
            sign_sequence_btn.click(
                run_sign_images,
                inputs=[sign_images, sign_audio_toggle],
                outputs=[
                    sign_sequence_preview,
                    sign_sequence_source,
                    sign_sequence_gesture,
                    sign_sequence_result,
                    sign_sequence_audio,
                    sign_sequence_status,
                ],
            )

        with gr.Tab("模式二：健听人士 -> 听障人士"):
            with gr.Row():
                speech_audio = gr.Audio(label="语音输入", type="filepath")
                speech_text = gr.Textbox(label="文本输入", lines=3, placeholder="也可以直接输入文本进行匹配。")
            speech_btn = gr.Button("执行语音/文本到手语样本匹配")
            speech_text_out = gr.Textbox(label="文本结果")
            speech_result = gr.Textbox(label="匹配说明", lines=12)
            speech_video = gr.Video(label="手语样本逐帧播放", height=420)
            speech_gallery = gr.Gallery(label="手语样本帧预览", columns=4, height=260)
            speech_status = gr.Textbox(label="状态")
            speech_btn.click(
                run_speech_to_sign,
                inputs=[speech_audio, speech_text],
                outputs=[speech_text_out, speech_result, speech_video, speech_gallery, speech_status],
            )
        return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
