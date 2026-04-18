import copy
import importlib.util
import os
import pickle
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from dataset.Dataset import Hrnet_Part2index
from modelling.model import build_model
from utils.misc import load_config, make_logger, neq_load_customized


@dataclass
class InferenceArtifacts:
    source_preview_bgr: np.ndarray
    gesture_preview_bgr: np.ndarray
    gloss_text: str
    translation_text: str
    stream_translations: Dict[str, str]
    frame_count: int
    notes: List[str]


class GestureExtractor:
    KEYPOINT_COUNT = 79

    def __init__(self, frame_size: Tuple[int, int] = (512, 512)) -> None:
        self.frame_width, self.frame_height = frame_size
        self._last_roi: Optional[Tuple[int, int, int, int]] = None

    def prepare_frames(self, frames_bgr: List[np.ndarray]) -> List[np.ndarray]:
        resized_frames = []
        for frame in frames_bgr:
            if frame is None:
                continue
            resized_frames.append(cv2.resize(frame, (self.frame_width, self.frame_height)))
        if not resized_frames:
            raise ValueError("未读取到有效图像帧。")

        self._last_roi = (0, 0, self.frame_width, self.frame_height)
        prepared = [frame.copy() for frame in resized_frames]
        if len(prepared) < 8:
            prepared.extend([prepared[-1].copy() for _ in range(8 - len(prepared))])

        valid_len = len(prepared) - (len(prepared) % 4)
        if valid_len == 0:
            valid_len = 4
        return prepared[:valid_len]

    def extract(self, frames_bgr: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        keypoints = []
        overlays = []
        for frame in frames_bgr:
            frame_keypoints, overlay = self._extract_single_frame(frame)
            keypoints.append(frame_keypoints)
            overlays.append(overlay)
        return np.stack(keypoints, axis=0), self.build_preview(overlays)

    def build_preview(self, frames_bgr: List[np.ndarray]) -> np.ndarray:
        sample_count = min(4, len(frames_bgr))
        indices = np.linspace(0, len(frames_bgr) - 1, sample_count, dtype=int)
        selected = [cv2.resize(frames_bgr[i], (256, 256)) for i in indices]
        while len(selected) < 4:
            selected.append(selected[-1].copy())
        top = np.hstack([selected[0], selected[1]])
        bottom = np.hstack([selected[2], selected[3]])
        return np.vstack([top, bottom])

    def _extract_single_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        overlay = frame_bgr.copy()
        frame_h, frame_w = frame_bgr.shape[:2]

        skin_mask = self._build_skin_mask(frame_bgr)
        skin_mask[int(frame_h * 0.86):, :] = 0
        skin_mask[:, : int(frame_w * 0.05)] = 0
        skin_mask[:, int(frame_w * 0.95):] = 0

        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidate_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < frame_w * frame_h * 0.002:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            candidate_boxes.append((x, y, w, h, area))
        candidate_boxes.sort(key=lambda item: item[4], reverse=True)

        face_box = self._default_face_box(frame_w, frame_h)
        hand_boxes = self._select_hand_boxes(candidate_boxes, face_box, frame_w, frame_h)
        body_box = self._build_body_box(face_box, hand_boxes, frame_h)

        for x, y, w, h in hand_boxes:
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (36, 178, 255), 2)
        cv2.rectangle(overlay, (face_box[0], face_box[1]), (face_box[0] + face_box[2], face_box[1] + face_box[3]), (0, 255, 120), 2)

        keypoints = []
        keypoints.extend(self._pose_points(body_box))
        keypoints.extend(self._face_other_points(face_box))
        keypoints.extend(self._mouth_points(face_box))
        left_hand, right_hand = self._normalize_hand_order(hand_boxes, frame_w, frame_h)
        keypoints.extend(self._hand_points(left_hand))
        keypoints.extend(self._hand_points(right_hand))

        keypoint_array = np.array(keypoints, dtype=np.float32)
        for x, y, conf in keypoint_array:
            if conf > 0:
                cv2.circle(overlay, (int(x), int(y)), 2, (0, 0, 255), -1)
        return keypoint_array, overlay

    def _estimate_signer_roi(self, frames_bgr: List[np.ndarray]) -> Tuple[int, int, int, int]:
        frame_h, frame_w = frames_bgr[0].shape[:2]
        boxes: List[Tuple[int, int, int, int]] = []
        prev_gray = None
        sample_step = max(len(frames_bgr) // 12, 1)
        is_static_input = len(frames_bgr) <= 8

        for idx, frame in enumerate(frames_bgr):
            if idx % sample_step != 0 and idx != len(frames_bgr) - 1:
                continue
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            skin_mask = self._build_skin_mask(frame)
            if prev_gray is None:
                motion_mask = np.zeros_like(gray)
            else:
                diff = cv2.absdiff(gray, prev_gray)
                _, motion_mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
                motion_mask = cv2.dilate(motion_mask, np.ones((5, 5), np.uint8), iterations=2)
            prev_gray = gray

            focus_mask = cv2.bitwise_or(skin_mask, motion_mask)
            focus_mask[: int(frame_h * 0.05), :] = 0
            focus_mask[int(frame_h * (0.96 if is_static_input else 0.90)):, :] = 0
            focus_mask[:, : int(frame_w * 0.06)] = 0
            focus_mask[:, int(frame_w * 0.94):] = 0
            focus_mask = cv2.morphologyEx(focus_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

            contours, _ = cv2.findContours(focus_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < frame_w * frame_h * 0.01:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                center_x = x + w * 0.5
                center_weight = 1.0 - min(abs(center_x - frame_w * 0.5) / (frame_w * 0.5), 1.0)
                min_height_ratio = 0.18 if is_static_input else 0.25
                if center_weight < 0.15 or h < frame_h * min_height_ratio:
                    continue
                boxes.append((x, y, x + w, y + h))

        if not boxes:
            return self._default_signer_roi(frame_w, frame_h, is_static_input=is_static_input)

        x1 = int(np.median([b[0] for b in boxes]))
        y1 = int(np.median([b[1] for b in boxes]))
        x2 = int(np.median([b[2] for b in boxes]))
        y2 = int(np.median([b[3] for b in boxes]))

        pad_x = int((x2 - x1) * (0.30 if is_static_input else 0.22))
        pad_top = int((y2 - y1) * 0.20)
        pad_bottom = int((y2 - y1) * (0.40 if is_static_input else 0.20))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_top)
        x2 = min(frame_w, x2 + pad_x)
        y2 = min(int(frame_h * (0.98 if is_static_input else 0.92)), y2 + pad_bottom)

        min_w = int(frame_w * (0.62 if is_static_input else 0.45))
        min_h = int(frame_h * (0.78 if is_static_input else 0.60))
        if x2 - x1 < min_w:
            center_x = (x1 + x2) // 2
            x1 = max(0, center_x - min_w // 2)
            x2 = min(frame_w, x1 + min_w)
        if y2 - y1 < min_h:
            center_y = (y1 + y2) // 2
            y1 = max(0, center_y - min_h // 2)
            y2 = min(int(frame_h * (0.98 if is_static_input else 0.92)), y1 + min_h)
        return x1, y1, x2, y2

    def _default_signer_roi(self, frame_w: int, frame_h: int, is_static_input: bool) -> Tuple[int, int, int, int]:
        if is_static_input:
            return (
                int(frame_w * 0.08),
                int(frame_h * 0.04),
                int(frame_w * 0.92),
                int(frame_h * 0.98),
            )
        return (
            int(frame_w * 0.12),
            int(frame_h * 0.04),
            int(frame_w * 0.88),
            int(frame_h * 0.90),
        )

    def _crop_and_normalize(self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = roi
        cropped = frame_bgr[y1:y2, x1:x2]
        if cropped.size == 0:
            cropped = frame_bgr
        return cv2.resize(cropped, (self.frame_width, self.frame_height))

    def _build_skin_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    def _default_face_box(self, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        width = int(frame_w * 0.22)
        height = int(frame_h * 0.18)
        return int((frame_w - width) * 0.5), int(frame_h * 0.12), width, height

    def _select_hand_boxes(self, candidate_boxes: List[Tuple[int, int, int, int, float]], face_box: Tuple[int, int, int, int], frame_w: int, frame_h: int) -> List[Tuple[int, int, int, int]]:
        selected = []
        face_bottom = face_box[1] + face_box[3]
        for x, y, w, h, _ in candidate_boxes:
            center_y = y + h / 2
            if center_y <= face_bottom * 0.8 or y >= frame_h * 0.86:
                continue
            selected.append((x, y, w, h))
            if len(selected) == 2:
                break
        while len(selected) < 2:
            default_x = int(frame_w * (0.22 if len(selected) == 0 else 0.62))
            default_y = int(frame_h * 0.42)
            selected.append((default_x, default_y, int(frame_w * 0.14), int(frame_h * 0.18)))
        return selected

    def _build_body_box(self, face_box: Tuple[int, int, int, int], hand_boxes: List[Tuple[int, int, int, int]], frame_h: int) -> Tuple[int, int, int, int]:
        left = min([face_box[0]] + [box[0] for box in hand_boxes])
        top = face_box[1]
        right = max([face_box[0] + face_box[2]] + [box[0] + box[2] for box in hand_boxes])
        bottom = min(frame_h - 1, max([face_box[1] + face_box[3]] + [box[1] + box[3] for box in hand_boxes]) + int(frame_h * 0.18))
        return left, top, max(1, right - left), max(1, bottom - top)

    def _pose_points(self, body_box: Tuple[int, int, int, int]) -> List[Tuple[float, float, float]]:
        x, y, w, h = body_box
        center_x = x + w * 0.5
        shoulder_y = y + h * 0.24
        elbow_y = y + h * 0.42
        wrist_y = y + h * 0.62
        hip_y = y + h * 0.72
        return [(center_x, y + h * 0.10, 1.0), (center_x, shoulder_y, 1.0), (x + w * 0.28, shoulder_y, 1.0), (x + w * 0.18, elbow_y, 1.0), (x + w * 0.12, wrist_y, 1.0), (x + w * 0.72, shoulder_y, 1.0), (x + w * 0.82, elbow_y, 1.0), (x + w * 0.88, wrist_y, 1.0), (x + w * 0.36, hip_y, 0.9), (center_x, hip_y * 0.98, 0.9), (x + w * 0.64, hip_y, 0.9)]

    def _face_other_points(self, face_box: Tuple[int, int, int, int]) -> List[Tuple[float, float, float]]:
        x, y, w, h = face_box
        cols = [0.15, 0.38, 0.62, 0.85]
        rows = [0.12, 0.28, 0.46, 0.64]
        return [(x + w * cx, y + h * ry, 0.85) for ry in rows for cx in cols]

    def _mouth_points(self, face_box: Tuple[int, int, int, int]) -> List[Tuple[float, float, float]]:
        x, y, w, h = face_box
        mouth_center_y = y + h * 0.76
        mouth_left = x + w * 0.28
        mouth_right = x + w * 0.72
        upper = mouth_center_y - h * 0.05
        lower = mouth_center_y + h * 0.05
        xs = np.linspace(mouth_left, mouth_right, 5)
        pts = [(float(px), float(upper), 0.9) for px in xs]
        pts.extend((float(px), float(lower), 0.9) for px in xs)
        return pts

    def _normalize_hand_order(self, hand_boxes: List[Tuple[int, int, int, int]], frame_w: int, frame_h: int) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
        if len(hand_boxes) < 2:
            left = (int(frame_w * 0.22), int(frame_h * 0.42), int(frame_w * 0.14), int(frame_h * 0.18))
            right = (int(frame_w * 0.62), int(frame_h * 0.42), int(frame_w * 0.14), int(frame_h * 0.18))
            return left, right
        ordered = sorted(hand_boxes, key=lambda box: box[0] + box[2] * 0.5)
        return ordered[0], ordered[1]

    def _hand_points(self, hand_box: Tuple[int, int, int, int]) -> List[Tuple[float, float, float]]:
        x, y, w, h = hand_box
        rows = [0.18, 0.34, 0.52, 0.72, 0.88]
        cols = [0.18, 0.42, 0.66, 0.86]
        pts = [(x + w * 0.5, y + h * 0.08, 0.95)]
        for ry in rows:
            for cx in cols:
                pts.append((x + w * cx, y + h * ry, 0.95))
        return pts[:21]

class TwoStreamSLTService:
    def __init__(self, project_root: Optional[str] = None, dataset_name: str = "csl-daily") -> None:
        self.project_root = project_root or os.path.dirname(os.path.abspath(__file__))
        self.dataset_name = dataset_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = GestureExtractor()
        self._s2g_model = None
        self._translation_models: Dict[str, torch.nn.Module] = {}
        self._ensemble_model = None
        self._stream_order = ["joint", "video", "keypoint"]
        self._official_keypoint_cache = None

    def run_on_image(self, image_path: str) -> InferenceArtifacts:
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"无法读取图片: {image_path}")
        return self.run_on_frames([frame], source_name=os.path.basename(image_path))

    def run_on_image_sequence(self, image_paths: List[str]) -> InferenceArtifacts:
        if not image_paths:
            raise ValueError("未提供图片序列。")
        sorted_paths = self._sort_image_paths(image_paths)
        frames = self._read_image_sequence(sorted_paths)
        sequence_name = os.path.basename(os.path.dirname(sorted_paths[0])) or os.path.basename(sorted_paths[0])
        return self.run_on_frames(
            frames,
            source_name=f"{sequence_name} ({len(frames)}帧图片序列)",
            sample_name=sequence_name,
        )

    def run_on_image_folder(self, folder_path: str) -> InferenceArtifacts:
        image_paths = self._list_image_files(folder_path)
        if not image_paths:
            raise ValueError(f"文件夹中未找到可用图片: {folder_path}")
        frames = self._read_image_sequence(image_paths)
        sample_name = os.path.basename(folder_path)
        return self.run_on_frames(
            frames,
            source_name=f"{sample_name} ({len(frames)}帧文件夹序列)",
            sample_name=sample_name,
        )

    def run_on_video(self, video_path: str, max_frames: int = 64) -> InferenceArtifacts:
        frames = self._read_video_frames(video_path, max_frames=max_frames)
        return self.run_on_frames(frames, source_name=os.path.basename(video_path))

    def run_on_camera_clip(self, camera_index: int = 0, max_frames: int = 64) -> InferenceArtifacts:
        frames = self._capture_camera_frames(camera_index=camera_index, max_frames=max_frames)
        return self.run_on_frames(frames, source_name=f"camera:{camera_index}")

    def run_on_frames(self, frames_bgr: List[np.ndarray], source_name: str = "input", sample_name: Optional[str] = None) -> InferenceArtifacts:
        self._check_runtime_dependencies()
        prepared_frames = self.extractor.prepare_frames(frames_bgr)
        official_keypoints = self._get_official_keypoints(sample_name=sample_name, target_len=len(prepared_frames))
        if official_keypoints is not None:
            keypoints_np = official_keypoints
            gesture_preview = self._build_official_keypoint_preview(prepared_frames, keypoints_np)
            keypoint_note = "检测到官方数据集样本，已使用 csl-daily-keypoints.pkl 中的官方关键点。"
        else:
            keypoints_np, gesture_preview = self.extractor.extract(prepared_frames)
            keypoint_note = "未匹配到官方样本关键点，回退到启发式关键点可视化。"
        source_preview = self.extractor.build_preview(prepared_frames)

        sgn_videos = self._frames_to_tensor(prepared_frames)
        sgn_keypoints = self._keypoints_to_tensor(keypoints_np)
        sgn_lengths = torch.tensor([len(prepared_frames)], dtype=torch.long, device=self.device)
        sgn_mask = torch.ones((1, len(prepared_frames)), dtype=torch.long, device=self.device)
        dummy_gloss = self._dummy_gloss_inputs()

        s2g_model, s2g_cfg = self._load_s2g_model()
        with torch.no_grad():
            recognition_outputs = s2g_model.recognition_network(
                is_train=False,
                gloss_labels=dummy_gloss["gloss_labels"],
                gls_lengths=dummy_gloss["gls_lengths"],
                sgn_videos=sgn_videos,
                sgn_lengths=sgn_lengths,
                sgn_keypoints=sgn_keypoints,
            )

        gloss_text, gloss_source = self._decode_best_gloss(
            model=s2g_model,
            recognition_outputs=recognition_outputs,
            beam_size=s2g_cfg["testing"]["cfg"]["recognition"]["beam_size"],
        )

        stream_transformer_inputs = []
        stream_translations = {}
        notes = [
            "当前 GUI 仅使用视觉信息，不读取字幕或 OCR 文本。",
            "当前默认保留整帧输入，仅进行时序缩放与关键点可视化，不做裁切。",
            keypoint_note,
            f"运行设备: {self.device}",
            f"输入帧数: {len(prepared_frames)}",
            f"输入源: {source_name}",
            f"Gloss 来源: {gloss_source}",
        ]

        for stream in self._stream_order:
            model, cfg = self._load_translation_model(stream)
            transformer_inputs = self._build_transformer_inputs(
                model=model,
                head_rgb_input=recognition_outputs["head_rgb_input"],
                head_keypoint_input=recognition_outputs["head_keypoint_input"],
                sgn_lengths=sgn_lengths,
                sgn_mask=sgn_mask,
                dummy_gloss=dummy_gloss,
            )
            stream_transformer_inputs.append(transformer_inputs)
            with torch.no_grad():
                generate_output = model.translation_network.generate(
                    inputs_embeds=transformer_inputs["inputs_embeds"],
                    attention_mask=transformer_inputs["attention_mask"],
                    **cfg["testing"]["cfg"]["translation"],
                )
            stream_translations[stream] = generate_output["decoded_sequences"][0]

        translation_text = stream_translations.get("joint", "")
        try:
            ensemble_model, ensemble_cfg = self._load_ensemble_model()
            with torch.no_grad():
                ensemble_output = ensemble_model.generate_txt(
                    transformer_inputs={
                        "inputs_embeds_list": [item["inputs_embeds"] for item in stream_transformer_inputs],
                        "attention_mask_list": [item["attention_mask"] for item in stream_transformer_inputs],
                    },
                    generate_cfg=ensemble_cfg["testing"]["cfg"]["translation"],
                )
            translation_text = ensemble_output["decoded_sequences"][0]
            notes.append("翻译结果来源: Three-stream ensemble")
        except Exception as exc:
            notes.append(f"Three-stream ensemble 不可用，已回退到 joint 分支: {exc}")

        return InferenceArtifacts(
            source_preview_bgr=source_preview,
            gesture_preview_bgr=gesture_preview,
            gloss_text=gloss_text,
            translation_text=translation_text,
            stream_translations=stream_translations,
            frame_count=len(prepared_frames),
            notes=notes,
        )

    def _frames_to_tensor(self, frames_bgr: List[np.ndarray]) -> torch.Tensor:
        tensors = []
        for frame_bgr in frames_bgr:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensors.append(torch.from_numpy(frame_rgb).permute(2, 0, 1))
        return torch.stack(tensors, dim=0).unsqueeze(0).to(self.device)

    def _keypoints_to_tensor(self, keypoints_np: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(keypoints_np).unsqueeze(0).to(self.device)

    def _decode_gloss(self, model, gloss_logits, input_lengths, beam_size: int) -> str:
        decoded = model.predict_gloss_from_logits(gloss_logits=gloss_logits, beam_size=beam_size, input_lengths=input_lengths)
        tokens = model.gloss_tokenizer.convert_ids_to_tokens(decoded)[0]
        return " ".join(tokens).strip()

    def _decode_best_gloss(self, model, recognition_outputs: Dict[str, torch.Tensor], beam_size: int) -> Tuple[str, str]:
        candidates = []
        decode_order = [
            ("ensemble_last", "ensemble_last_gloss_logits", recognition_outputs.get("input_lengths")),
            ("fuse", "fuse_gloss_logits", recognition_outputs.get("input_lengths")),
            ("rgb", "rgb_gloss_logits", recognition_outputs.get("input_lengths")),
            ("keypoint", "keypoint_gloss_logits", recognition_outputs.get("input_lengths")),
        ]
        for source_name, logits_key, input_lengths in decode_order:
            gloss_logits = recognition_outputs.get(logits_key)
            if gloss_logits is None or input_lengths is None:
                continue
            try:
                gloss_text = self._decode_gloss(model, gloss_logits, input_lengths, beam_size)
            except Exception:
                continue
            candidates.append((source_name, gloss_text))

        non_empty = [(source, text) for source, text in candidates if text.strip()]
        if non_empty:
            non_empty.sort(key=lambda item: len(item[1].split()), reverse=True)
            return non_empty[0][1], non_empty[0][0]
        if candidates:
            return candidates[0][1], candidates[0][0]
        return "", "none"

    def _build_transformer_inputs(self, model, head_rgb_input: torch.Tensor, head_keypoint_input: torch.Tensor, sgn_lengths: torch.Tensor, sgn_mask: torch.Tensor, dummy_gloss: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            recognition_outputs = self._feature_forward_no_loss(
                recognition_network=model.recognition_network,
                head_rgb_input=head_rgb_input,
                head_keypoint_input=head_keypoint_input,
                sgn_lengths=sgn_lengths,
                sgn_mask=sgn_mask,
            )
            mapped_feature = model.vl_mapper(recognition_outputs)
            return model.translation_network.prepare_feature_inputs(input_feature=mapped_feature, input_lengths=recognition_outputs["input_lengths"])

    def _dummy_gloss_inputs(self) -> Dict[str, torch.Tensor]:
        s2g_model, _ = self._load_s2g_model()
        tokenized = s2g_model.gloss_tokenizer(["<s>"])
        return {"gloss_labels": tokenized["gloss_labels"].to(self.device), "gls_lengths": tokenized["gls_lengths"].to(self.device)}

    def _load_s2g_model(self):
        if self._s2g_model is None:
            cfg = self._patch_config(load_config(self._abs_path("experiments", "configs", "TwoStream", f"{self.dataset_name}_s2g.yaml")), model_kind="s2g")
            self._ensure_logger(cfg["training"]["model_dir"], "gui_s2g.log")
            model = build_model(cfg)
            self._load_checkpoint(model, self._abs_path("results", f"{self.dataset_name}_s2g", "ckpts", "best.ckpt"))
            model.eval()
            self._s2g_model = (model, cfg)
        return self._s2g_model

    def _load_translation_model(self, stream: str):
        if stream not in self._translation_models:
            cfg = self._patch_config(load_config(self._abs_path("experiments", "configs", "TwoStream", f"{self.dataset_name}_s2t_{stream}.yaml")), model_kind=f"s2t_{stream}")
            self._ensure_logger(cfg["training"]["model_dir"], f"gui_s2t_{stream}.log")
            model = build_model(cfg)
            self._load_checkpoint(model, self._abs_path("results", f"{self.dataset_name}_{stream}", "ckpts", "best.ckpt"))
            model.eval()
            self._translation_models[stream] = (model, cfg)
        return self._translation_models[stream]
    def _load_ensemble_model(self):
        if self._ensemble_model is None:
            cfg = self._patch_config(load_config(self._abs_path("experiments", "configs", "TwoStream", f"{self.dataset_name}_s2t_ensemble.yaml")), model_kind="s2t_ensemble")
            self._ensure_logger(cfg["training"]["model_dir"], "gui_s2t_ensemble.log")
            model = build_model(cfg)
            model.eval()
            self._ensemble_model = (model, cfg)
        return self._ensemble_model

    def _load_checkpoint(self, model: torch.nn.Module, ckpt_path: str) -> None:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"未找到模型权重: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=self.device)
        neq_load_customized(model, state_dict["model_state"], verbose=False)

    def _feature_forward_no_loss(self, recognition_network, head_rgb_input: torch.Tensor, head_keypoint_input: torch.Tensor, sgn_lengths: torch.Tensor, sgn_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        if recognition_network.input_streams == ["rgb"]:
            outputs = recognition_network.visual_head(x=head_rgb_input, mask=sgn_mask, valid_len_in=sgn_lengths)
            outputs["gloss_feature"] = outputs["gloss_probabilities"]
            outputs["input_lengths"] = outputs["valid_len_out"]
            return outputs

        if recognition_network.input_streams == ["keypoint"]:
            outputs = recognition_network.visual_head_keypoint(x=head_keypoint_input, mask=sgn_mask, valid_len_in=sgn_lengths)
            outputs["gloss_feature"] = outputs["gloss_probabilities"]
            outputs["input_lengths"] = outputs["valid_len_out"]
            return outputs

        head_input_dict = {"rgb": head_rgb_input, "keypoint": head_keypoint_input}
        visual_head_dict = {"rgb": recognition_network.visual_head, "keypoint": recognition_network.visual_head_keypoint}
        if "triplehead" in recognition_network.fuse_method:
            visual_head_dict["fuse"] = recognition_network.visual_head_fuse
            if "cat" in recognition_network.fuse_method:
                if recognition_network.cfg.get("cat_order", "pose_first") == "rgb_first":
                    head_input_dict["fuse"] = torch.cat([head_rgb_input, head_keypoint_input], dim=-1)
                else:
                    head_input_dict["fuse"] = torch.cat([head_keypoint_input, head_rgb_input], dim=-1)
            else:
                head_input_dict["fuse"] = head_rgb_input + head_keypoint_input

        outputs: Dict[str, torch.Tensor] = {"ensemble_last_gloss_logits": 0}
        last_valid_len = sgn_lengths
        for stream_name, visual_head in visual_head_dict.items():
            stream_outputs = visual_head(x=head_input_dict[stream_name], mask=sgn_mask, valid_len_in=sgn_lengths)
            for key, value in stream_outputs.items():
                outputs[f"{stream_name}_{key}"] = value
            outputs["ensemble_last_gloss_logits"] += stream_outputs["gloss_probabilities"]
            last_valid_len = stream_outputs["valid_len_out"]

        outputs["ensemble_last_gloss_logits"] = outputs["ensemble_last_gloss_logits"].log()
        outputs["ensemble_last_gloss_probabilities_log"] = outputs["ensemble_last_gloss_logits"].log_softmax(2)
        outputs["ensemble_last_gloss_probabilities"] = outputs["ensemble_last_gloss_logits"].softmax(2)
        outputs["input_lengths"] = last_valid_len

        ensemble_name = recognition_network.cfg.get("gloss_feature_ensemble", "fuse_gloss_feature")
        if "gloss_probabilities" in ensemble_name or "gloss_feature" in ensemble_name:
            outputs["gloss_feature"] = outputs[ensemble_name]
        else:
            outputs["gloss_feature"] = outputs["fuse_gloss_probabilities"]
        return outputs

    def _patch_config(self, cfg: dict, model_kind: str) -> dict:
        cfg = copy.deepcopy(cfg)
        cfg["device"] = self.device
        if "training" in cfg and "batch_size" in cfg["training"]:
            cfg["training"]["batch_size"] = 1

        if "data" in cfg:
            path_keys = ["zip_file", "keypoint_file", "train", "dev", "test", "dev_head_keypoint_input", "dev_head_rgb_input", "test_head_keypoint_input", "test_head_rgb_input", "train_head_keypoint_input", "train_head_rgb_input"]
            for key in path_keys:
                if key in cfg["data"] and isinstance(cfg["data"][key], str):
                    cfg["data"][key] = self._make_abs_if_exists(cfg["data"][key])
            if "dev_inputs_embeds" in cfg["data"]:
                cfg["data"]["dev_inputs_embeds"] = [self._make_abs_if_exists(item) for item in cfg["data"]["dev_inputs_embeds"]]
            if "test_inputs_embeds" in cfg["data"]:
                cfg["data"]["test_inputs_embeds"] = [self._make_abs_if_exists(item) for item in cfg["data"]["test_inputs_embeds"]]

        if "model" in cfg and "RecognitionNetwork" in cfg["model"]:
            rec_cfg = cfg["model"]["RecognitionNetwork"]
            for key in ["pretrained_path_rgb", "pretrained_path_keypoint"]:
                if key in rec_cfg:
                    rec_cfg[key] = self._make_abs_if_exists(rec_cfg[key])
            if "GlossTokenizer" in rec_cfg and "gloss2id_file" in rec_cfg["GlossTokenizer"]:
                rec_cfg["GlossTokenizer"]["gloss2id_file"] = self._make_abs_if_exists(rec_cfg["GlossTokenizer"]["gloss2id_file"])
            for backbone_key in ["s3d", "keypoint_s3d"]:
                if backbone_key in rec_cfg and "pretrained_ckpt" in rec_cfg[backbone_key]:
                    rec_cfg[backbone_key]["pretrained_ckpt"] = self._make_abs_if_exists(rec_cfg[backbone_key]["pretrained_ckpt"])

        if "model" in cfg and "TranslationNetwork" in cfg["model"]:
            trans_cfg = cfg["model"]["TranslationNetwork"]
            if "GlossEmbedding" in trans_cfg:
                trans_cfg["GlossEmbedding"]["gloss2embed_file"] = self._make_abs_if_exists(trans_cfg["GlossEmbedding"]["gloss2embed_file"])
            if "GlossTokenizer" in trans_cfg and "gloss2id_file" in trans_cfg["GlossTokenizer"]:
                trans_cfg["GlossTokenizer"]["gloss2id_file"] = self._make_abs_if_exists(trans_cfg["GlossTokenizer"]["gloss2id_file"])
            if "TextTokenizer" in trans_cfg:
                trans_cfg["TextTokenizer"]["pretrained_model_name_or_path"] = self._make_abs_if_exists(trans_cfg["TextTokenizer"]["pretrained_model_name_or_path"])
                trans_cfg["TextTokenizer"]["pruneids_file"] = self._make_abs_if_exists(trans_cfg["TextTokenizer"]["pruneids_file"])
            if "pretrained_model_name_or_path" in trans_cfg:
                trans_cfg["pretrained_model_name_or_path"] = self._make_abs_if_exists(trans_cfg["pretrained_model_name_or_path"])
            if "load_ckpt" in trans_cfg:
                load_ckpt = self._make_abs_if_exists(trans_cfg["load_ckpt"])
                if os.path.exists(load_ckpt):
                    trans_cfg["load_ckpt"] = load_ckpt
                else:
                    trans_cfg.pop("load_ckpt")

        if "model" in cfg and "TranslationNetwork_Ensemble" in cfg["model"]:
            ensemble_cfg = cfg["model"]["TranslationNetwork_Ensemble"]
            if "GlossEmbedding" in ensemble_cfg:
                ensemble_cfg["GlossEmbedding"]["gloss2embed_file"] = self._make_abs_if_exists(ensemble_cfg["GlossEmbedding"]["gloss2embed_file"])
            if "GlossTokenizer" in ensemble_cfg and "gloss2id_file" in ensemble_cfg["GlossTokenizer"]:
                ensemble_cfg["GlossTokenizer"]["gloss2id_file"] = self._make_abs_if_exists(ensemble_cfg["GlossTokenizer"]["gloss2id_file"])
            if "TextTokenizer" in ensemble_cfg:
                ensemble_cfg["TextTokenizer"]["pretrained_model_name_or_path"] = self._make_abs_if_exists(ensemble_cfg["TextTokenizer"]["pretrained_model_name_or_path"])
                ensemble_cfg["TextTokenizer"]["pruneids_file"] = self._make_abs_if_exists(ensemble_cfg["TextTokenizer"]["pruneids_file"])
            if "pretrained_model_name_or_path" in ensemble_cfg:
                preferred_pretrained = self._make_abs_if_exists(ensemble_cfg["pretrained_model_name_or_path"])
                if os.path.exists(preferred_pretrained):
                    ensemble_cfg["pretrained_model_name_or_path"] = preferred_pretrained
                else:
                    ensemble_cfg["pretrained_model_name_or_path"] = ensemble_cfg["TextTokenizer"]["pretrained_model_name_or_path"]
            ensemble_cfg["load_ckpts"] = [self._abs_path("results", f"{self.dataset_name}_{stream}", "ckpts", "best.ckpt") for stream in self._stream_order]

        if model_kind == "s2t_ensemble":
            cfg["training"]["model_dir"] = self._abs_path("results", f"{self.dataset_name}_ensemble_runtime")
        elif model_kind.startswith("s2t_"):
            cfg["training"]["model_dir"] = self._abs_path("results", f"{self.dataset_name}_{model_kind.split('_', 1)[1]}")
        elif model_kind == "s2g":
            cfg["training"]["model_dir"] = self._abs_path("results", f"{self.dataset_name}_s2g")
        return cfg

    def _read_video_frames(self, video_path: str, max_frames: int = 64) -> List[np.ndarray]:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        frames = []
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        sample_step = max(total_frames // max_frames, 1) if total_frames > 0 else 1
        index = 0
        while len(frames) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if index % sample_step == 0:
                frames.append(frame)
            index += 1
        capture.release()
        if not frames:
            raise ValueError("视频中未采集到有效帧。")
        return frames

    def _read_image_sequence(self, image_paths: List[str]) -> List[np.ndarray]:
        frames = []
        for image_path in image_paths:
            frame = cv2.imread(image_path)
            if frame is None:
                continue
            frames.append(frame)
        if not frames:
            raise ValueError("图片序列中未读取到有效帧。")
        return frames

    def _capture_camera_frames(self, camera_index: int = 0, max_frames: int = 64) -> List[np.ndarray]:
        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            raise ValueError(f"无法打开摄像头: {camera_index}")
        frames = []
        while len(frames) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()
        if not frames:
            raise ValueError("未从摄像头采集到图像。")
        return frames

    def _abs_path(self, *parts: str) -> str:
        return os.path.join(self.project_root, *parts)

    def _ensure_logger(self, model_dir: str, log_file: str) -> None:
        os.makedirs(model_dir, exist_ok=True)
        make_logger(model_dir=model_dir, log_file=log_file)

    def _check_runtime_dependencies(self) -> None:
        missing = []
        if importlib.util.find_spec("sentencepiece") is None:
            missing.append("sentencepiece")
        if missing:
            raise RuntimeError("当前环境缺少翻译所需依赖: {}。\n请先在 `slt_py37` 环境中安装后再重新启动 GUI。\n推荐命令:\npip install sentencepiece\n或者:\nconda install -c conda-forge sentencepiece".format(", ".join(missing)))

    def _make_abs_if_exists(self, path_value: str) -> str:
        normalized = path_value.replace("/", os.sep).replace("\\", os.sep)
        if os.path.isabs(normalized):
            return normalized
        direct = os.path.normpath(os.path.join(self.project_root, normalized))
        if os.path.exists(direct):
            return direct
        stripped = normalized
        while stripped.startswith(".." + os.sep):
            stripped = stripped[3:]
        while stripped.startswith("." + os.sep):
            stripped = stripped[2:]
        candidate = os.path.normpath(os.path.join(self.project_root, stripped))
        if os.path.exists(candidate):
            return candidate
        return candidate

    def _list_image_files(self, folder_path: str) -> List[str]:
        supported_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_paths = [
            os.path.join(folder_path, name)
            for name in os.listdir(folder_path)
            if os.path.splitext(name)[1].lower() in supported_exts
        ]
        return self._sort_image_paths(image_paths)

    def _sort_image_paths(self, image_paths: List[str]) -> List[str]:
        def natural_key(path_value: str):
            filename = os.path.basename(path_value)
            parts = re.split(r"(\d+)", filename)
            return [int(part) if part.isdigit() else part.lower() for part in parts]

        return sorted(image_paths, key=natural_key)

    def _load_official_keypoints(self):
        if self._official_keypoint_cache is None:
            keypoint_path = self._abs_path("data", self.dataset_name, f"{self.dataset_name}-keypoints.pkl")
            if not os.path.isfile(keypoint_path):
                self._official_keypoint_cache = {}
            else:
                with open(keypoint_path, "rb") as handle:
                    self._official_keypoint_cache = pickle.load(handle)
        return self._official_keypoint_cache

    def _get_official_keypoints(self, sample_name: Optional[str], target_len: int) -> Optional[np.ndarray]:
        if not sample_name:
            return None
        name2all_keypoints = self._load_official_keypoints()
        if sample_name not in name2all_keypoints:
            return None

        all_keypoints = name2all_keypoints[sample_name]
        parts = []
        for key_name in sorted(["pose", "mouth_half", "hand", "face_others_1_3"]):
            for source_key, selected_index in Hrnet_Part2index[key_name]:
                parts.append(all_keypoints[source_key][:, selected_index])
        keypoints = np.concatenate(parts, axis=1).astype(np.float32)
        if keypoints.shape[0] >= target_len:
            return keypoints[:target_len]
        if keypoints.shape[0] == 0:
            return None
        padding = np.repeat(keypoints[-1:, :, :], target_len - keypoints.shape[0], axis=0)
        return np.concatenate([keypoints, padding], axis=0)

    def _build_official_keypoint_preview(self, frames_bgr: List[np.ndarray], keypoints_np: np.ndarray) -> np.ndarray:
        overlays = []
        for frame_bgr, frame_keypoints in zip(frames_bgr, keypoints_np):
            overlay = frame_bgr.copy()
            valid_points = frame_keypoints[frame_keypoints[:, 2] > 0]
            if len(valid_points) > 0:
                x1 = max(0, int(valid_points[:, 0].min()) - 12)
                y1 = max(0, int(valid_points[:, 1].min()) - 12)
                x2 = min(frame_bgr.shape[1] - 1, int(valid_points[:, 0].max()) + 12)
                y2 = min(frame_bgr.shape[0] - 1, int(valid_points[:, 1].max()) + 12)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (36, 178, 255), 2)
            for x, y, conf in frame_keypoints:
                if conf > 0:
                    cv2.circle(overlay, (int(x), int(y)), 2, (0, 0, 255), -1)
            overlays.append(overlay)
        return self.extractor.build_preview(overlays)
