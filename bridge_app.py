from __future__ import annotations

import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, simpledialog

import cv2
from PIL import Image, ImageTk

# Module folder macros for version swapping.
SLRT_BACKUP_FOLDER = "SLRT_v1"
SLRT_RUNTIME_FOLDER = "slrt_runtime_v2"
ASR_FOLDER = "asr_faster_whisper_v1"
TTS_FOLDER = "tts_edge_v1"
SIGN_MATCH_FOLDER = "text_to_sign_match_v1"
COMMON_FOLDER = "common_v1"
ASSET_FOLDER = "bridge_assets_v1"

ROOT_DIR = Path(__file__).resolve().parent
for module_folder in (COMMON_FOLDER, SLRT_RUNTIME_FOLDER, ASR_FOLDER, TTS_FOLDER, SIGN_MATCH_FOLDER):
    module_path = ROOT_DIR / module_folder
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from asr_faster_whisper_v1.service import ASRService
from common_v1.bridge_paths import ASSET_DIR, BRIDGE_OUTPUT_DIR
from common_v1.ui_helpers import BridgeTheme, add_tooltip, create_card, load_tk_image
from slrt_runtime_v2.service import SLRTRuntimeService
from text_to_sign_match_v1.service import SignMatchService
from tts_edge_v1.service import TTSResult, TTSService


class SignSpeechBridgeApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Sign Speech Bridge")
        self.root.geometry("1820x1220")
        self.root.minsize(1640, 1020)
        self.root.configure(bg=BridgeTheme.BG)

        self.slrt_service = SLRTRuntimeService()
        self.asr_service = ASRService()
        self.tts_service = TTSService()
        self.sign_match_service = SignMatchService()

        self.mode_var = tk.StringVar(value="sign_to_speech")
        self.status_var = tk.StringVar(value="请选择交流方向，再导入手语视频、图片序列或语音文件。")
        self.text_output_var = tk.BooleanVar(value=True)
        self.audio_output_var = tk.BooleanVar(value=True)
        self.playback_speed_var = tk.IntVar(value=240)

        self._hero_photo = None
        self._icon_images: dict[str, ImageTk.PhotoImage] = {}
        self._source_photo = None
        self._gesture_photo = None
        self._match_photo = None
        self._playback_frames_bgr: list = []
        self._playback_index = 0
        self._playback_job = None
        self._playback_running = False
        self._match_playback_frames_bgr: list = []
        self._match_playback_index = 0
        self._match_playback_job = None
        self._match_playback_running = False
        self._last_tts_result: TTSResult | None = None
        self._last_sign_summary: str = ""
        self._last_speech_summary: str = ""

        self._load_icons()
        self._build_layout()

    def _load_icons(self) -> None:
        icon_map = {
            "hand": "hand_icon.png",
            "voice": "voice_icon.png",
            "bridge": "bridge_icon.png",
        }
        for key, filename in icon_map.items():
            image = load_tk_image(ASSET_DIR / filename, (24, 24))
            if image is not None:
                self._icon_images[key] = image

    def _build_layout(self) -> None:
        self._build_header()
        self._build_mode_switch()
        self._build_pages()
        self._switch_mode("sign_to_speech")

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=BridgeTheme.BG)
        header.pack(fill=tk.X, padx=10, pady=(10, 6))

        hero = tk.Frame(header, bg=BridgeTheme.PRIMARY, height=112, highlightbackground=BridgeTheme.BORDER, highlightthickness=1)
        hero.pack(fill=tk.X)
        hero.pack_propagate(False)

        hero_image = load_tk_image(ASSET_DIR / "hero_bg.png", (1700, 112))
        if hero_image is not None:
            self._hero_photo = hero_image
            tk.Label(hero, image=hero_image, bd=0).place(relx=1.0, rely=0.0, anchor="ne")

        tk.Label(
            hero,
            text="Sign Speech Bridge",
            bg=BridgeTheme.PRIMARY,
            fg="#f8f6ef",
            font=("Microsoft YaHei UI", 24, "bold"),
        ).pack(anchor=tk.W, padx=20, pady=(14, 2))
        tk.Label(
            hero,
            text="面向无障碍沟通的双向工作台：手语识别与翻译、ASR（语音识别）、TTS（语音合成）与文字到手语样本匹配。",
            bg=BridgeTheme.PRIMARY,
            fg="#d7ebe7",
            font=("Microsoft YaHei UI", 10),
        ).pack(anchor=tk.W, padx=20)

    def _build_mode_switch(self) -> None:
        row = tk.Frame(self.root, bg=BridgeTheme.BG)
        row.pack(fill=tk.X, padx=10, pady=(0, 6))

        switch_card = tk.Frame(row, bg=BridgeTheme.CARD, highlightbackground=BridgeTheme.BORDER, highlightthickness=1)
        switch_card.pack(side=tk.LEFT)

        self.sign_mode_btn = self._make_switch_button(
            switch_card,
            "1 听障人士 → 健听人士",
            "手语视频 / 图片序列 -> 手语识别与翻译 -> 文本 / 语音输出",
            "sign_to_speech",
            self._icon_images.get("hand"),
        )
        self.sign_mode_btn.pack(side=tk.LEFT, padx=10, pady=10)

        self.speech_mode_btn = self._make_switch_button(
            switch_card,
            "2 健听人士 → 听障人士",
            "语音输入 -> ASR（语音识别）-> 文本 -> 手语样本匹配 / 文本输出",
            "speech_to_sign",
            self._icon_images.get("voice"),
        )
        self.speech_mode_btn.pack(side=tk.LEFT, padx=(0, 10), pady=10)

        status_card = tk.Frame(row, bg=BridgeTheme.CARD, highlightbackground=BridgeTheme.BORDER, highlightthickness=1)
        status_card.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(12, 0))
        tk.Label(
            status_card,
            textvariable=self.status_var,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.MUTED,
            anchor="w",
            justify="left",
            font=("Microsoft YaHei UI", 9),
            padx=16,
            pady=10,
        ).pack(fill=tk.X)

    def _make_switch_button(self, parent: tk.Widget, title: str, tip: str, mode: str, icon) -> tk.Button:
        button = tk.Button(
            parent,
            text=title,
            image=icon,
            compound=tk.LEFT,
            command=lambda: self._switch_mode(mode),
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.TEXT,
            activebackground=BridgeTheme.PRIMARY_SOFT,
            activeforeground=BridgeTheme.TEXT,
            relief=tk.FLAT,
            padx=16,
            pady=10,
            cursor="hand2",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        add_tooltip(button, tip)
        return button

    def _build_pages(self) -> None:
        self.page_host = tk.Frame(self.root, bg=BridgeTheme.BG)
        self.page_host.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.page_host.grid_rowconfigure(0, weight=1)
        self.page_host.grid_columnconfigure(0, weight=1)

        self.sign_page = tk.Frame(self.page_host, bg=BridgeTheme.BG)
        self.speech_page = tk.Frame(self.page_host, bg=BridgeTheme.BG)
        self.sign_page.grid(row=0, column=0, sticky="nsew")
        self.speech_page.grid(row=0, column=0, sticky="nsew")

        self._build_sign_page()
        self._build_speech_page()

    def _build_sign_page(self) -> None:
        self.sign_page.grid_columnconfigure(0, weight=1)
        self.sign_page.grid_rowconfigure(1, weight=4)
        self.sign_page.grid_rowconfigure(2, weight=0)

        toolbar_card, toolbar_body = create_card(
            self.sign_page,
            "模式一：听障人士 → 健听人士",
            subtitle="手语视频 / 图片序列 -> SLRT（手语识别与翻译）-> 文本 / TTS（语音合成）",
        )
        toolbar_card.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self._build_sign_toolbar_main(toolbar_body)

        content = tk.PanedWindow(self.sign_page, orient=tk.HORIZONTAL, sashrelief=tk.FLAT, bg=BridgeTheme.BG, bd=0)
        content.grid(row=1, column=0, sticky="nsew")

        left_panel = tk.Frame(content, bg=BridgeTheme.BG)
        right_panel = tk.Frame(content, bg=BridgeTheme.BG)
        content.add(left_panel, minsize=1380, stretch="always")
        content.add(right_panel, minsize=340)

        left_panel.grid_columnconfigure(0, weight=1)
        left_panel.grid_rowconfigure(0, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)
        right_panel.grid_rowconfigure(0, weight=1)

        preview_card, preview_body = create_card(
            left_panel,
            "输入与关键点预览",
            subtitle="左侧为原始输入，右侧为关键点可视化；预览图会按比例完整显示，不再强行裁剪。",
        )
        preview_card.grid(row=0, column=0, sticky="nsew")
        self._build_sign_preview_panel(preview_body)

        result_card, result_body = create_card(
            right_panel,
            "识别与输出",
            subtitle="Gloss（手语词序）、翻译文本、语音输出与中间说明。",
        )
        result_card.grid(row=0, column=0, sticky="nsew")
        self.sign_result_text = scrolledtext.ScrolledText(result_body, font=("Consolas", 10), wrap=tk.WORD, relief=tk.FLAT, width=38)
        self.sign_result_text.pack(fill=tk.BOTH, expand=True)

        log_card, log_body = create_card(
            self.sign_page,
            "模式一日志",
            subtitle="手语到文字 / 语音的执行日志。日志同样会打印到 PyCharm 运行窗口。",
        )
        log_card.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.sign_log_text = scrolledtext.ScrolledText(log_body, font=("Consolas", 9), height=5, wrap=tk.WORD, relief=tk.FLAT)
        self.sign_log_text.pack(fill=tk.BOTH, expand=True)

    def _build_sign_toolbar(self, parent: tk.Widget) -> None:
        button_row = tk.Frame(parent, bg=BridgeTheme.CARD)
        button_row.pack(fill=tk.X)

        buttons = [
            ("导入手语视频", self._run_sign_video, "选择连续手语视频并执行识别与翻译。", "hand"),
            ("导入图片序列", self._run_sign_image_sequence, "选择多张连续图片，按时间顺序组成手语序列。", "hand"),
            ("导入文件夹序列", self._run_sign_image_folder, "选择包含连续图片的文件夹。", "bridge"),
            ("逐帧播放", self._toggle_playback, "对已导入的图片序列执行逐帧播放。", "hand"),
            ("重复播放语音", self._replay_tts_audio, "重新播放最近一次语音合成结果。", "voice"),
            ("打开 SLRT 子模块", self._open_slrt_module, "打开独立的 SLRT（手语识别与翻译）界面。", "bridge"),
        ]
        for text, command, tip, icon_key in buttons:
            btn = tk.Button(
                button_row,
                text=text,
                image=self._icon_images.get(icon_key),
                compound=tk.LEFT,
                command=command,
                bg=BridgeTheme.PRIMARY,
                fg="white",
                relief=tk.FLAT,
                padx=10,
                pady=7,
                cursor="hand2",
                font=("Microsoft YaHei UI", 9, "bold"),
            )
            btn.pack(side=tk.LEFT, padx=(0, 10))
            add_tooltip(btn, tip)

        option_row = tk.Frame(parent, bg=BridgeTheme.CARD)
        option_row.pack(fill=tk.X, pady=(10, 0))

        self.text_check = tk.Checkbutton(
            option_row,
            text="输出文本（可复制）",
            variable=self.text_output_var,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.TEXT,
            selectcolor=BridgeTheme.CARD,
            font=("Microsoft YaHei UI", 9),
        )
        self.text_check.pack(side=tk.LEFT)
        add_tooltip(self.text_check, "开启后，在结果区展示识别与翻译文本。")

        self.audio_check = tk.Checkbutton(
            option_row,
            text="输出语音（TTS，语音合成）",
            variable=self.audio_output_var,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.TEXT,
            selectcolor=BridgeTheme.CARD,
            font=("Microsoft YaHei UI", 9),
        )
        self.audio_check.pack(side=tk.LEFT, padx=(16, 0))
        add_tooltip(self.audio_check, "开启后，会尝试自动播放语音结果。")

        tk.Label(
            option_row,
            text="逐帧播放间隔（毫秒）",
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.MUTED,
            font=("Microsoft YaHei UI", 9),
        ).pack(side=tk.LEFT, padx=(22, 8))

        speed_scale = tk.Scale(
            option_row,
            from_=80,
            to=600,
            resolution=20,
            orient=tk.HORIZONTAL,
            variable=self.playback_speed_var,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.TEXT,
            highlightthickness=0,
            length=160,
        )
        speed_scale.pack(side=tk.LEFT)
        add_tooltip(speed_scale, "数值越小，逐帧播放越快。")

    def _build_sign_toolbar_main(self, parent: tk.Widget) -> None:
        button_row = tk.Frame(parent, bg=BridgeTheme.CARD)
        button_row.pack(fill=tk.X)

        buttons = [
            ("导入手语视频", self._run_sign_video, "选择连续手语视频并执行识别与翻译。", "hand"),
            ("摄像头实时", self._run_sign_camera, "使用摄像头进行实时手语识别与翻译。", "hand"),
            ("导入图片序列", self._run_sign_image_sequence, "选择多张连续图片，按时间顺序组成手语序列。", "hand"),
            ("导入文件夹序列", self._run_sign_image_folder, "选择包含连续图片的文件夹。", "bridge"),
            ("逐帧播放", self._toggle_playback, "对已导入的图片序列执行逐帧播放。", "hand"),
            ("重复播放语音", self._replay_tts_audio, "重新播放最近一次语音合成结果。", "voice"),
        ]
        for text, command, tip, icon_key in buttons:
            btn = tk.Button(
                button_row,
                text=text,
                image=self._icon_images.get(icon_key),
                compound=tk.LEFT,
                command=command,
                bg=BridgeTheme.PRIMARY,
                fg="white",
                relief=tk.FLAT,
                padx=10,
                pady=7,
                cursor="hand2",
                font=("Microsoft YaHei UI", 9, "bold"),
            )
            btn.pack(side=tk.LEFT, padx=(0, 10))
            add_tooltip(btn, tip)

        option_row = tk.Frame(parent, bg=BridgeTheme.CARD)
        option_row.pack(fill=tk.X, pady=(10, 0))

        self.text_check = tk.Checkbutton(
            option_row,
            text="输出文本（可复制）",
            variable=self.text_output_var,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.TEXT,
            selectcolor=BridgeTheme.CARD,
            font=("Microsoft YaHei UI", 9),
        )
        self.text_check.pack(side=tk.LEFT)
        add_tooltip(self.text_check, "开启后，在结果区展示识别与翻译文本。")

        self.audio_check = tk.Checkbutton(
            option_row,
            text="输出语音（TTS，语音合成）",
            variable=self.audio_output_var,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.TEXT,
            selectcolor=BridgeTheme.CARD,
            font=("Microsoft YaHei UI", 9),
        )
        self.audio_check.pack(side=tk.LEFT, padx=(16, 0))
        add_tooltip(self.audio_check, "开启后，会尝试自动播放语音结果。")

        tk.Label(
            option_row,
            text="逐帧播放间隔（毫秒）",
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.MUTED,
            font=("Microsoft YaHei UI", 9),
        ).pack(side=tk.LEFT, padx=(22, 8))

        speed_scale = tk.Scale(
            option_row,
            from_=80,
            to=600,
            resolution=20,
            orient=tk.HORIZONTAL,
            variable=self.playback_speed_var,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.TEXT,
            highlightthickness=0,
            length=160,
        )
        speed_scale.pack(side=tk.LEFT)
        add_tooltip(speed_scale, "数值越小，逐帧播放越快。")

    def _build_sign_preview_panel(self, parent: tk.Widget) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        source_panel = tk.Frame(parent, bg=BridgeTheme.PANEL, height=700, highlightbackground=BridgeTheme.BORDER, highlightthickness=1)
        source_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        source_panel.grid_propagate(False)
        source_panel.grid_columnconfigure(0, weight=1)
        source_panel.grid_rowconfigure(1, weight=1)
        tk.Label(
            source_panel,
            text="原始输入预览",
            bg=BridgeTheme.PANEL,
            fg=BridgeTheme.TEXT,
            font=("Microsoft YaHei UI", 10, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=10, pady=(8, 4))
        self.source_label = tk.Label(source_panel, bg=BridgeTheme.PANEL, bd=0, anchor="center")
        self.source_label.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        gesture_panel = tk.Frame(parent, bg=BridgeTheme.PANEL, height=700, highlightbackground=BridgeTheme.BORDER, highlightthickness=1)
        gesture_panel.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        gesture_panel.grid_propagate(False)
        gesture_panel.grid_columnconfigure(0, weight=1)
        gesture_panel.grid_rowconfigure(1, weight=1)
        tk.Label(
            gesture_panel,
            text="关键点可视化预览",
            bg=BridgeTheme.PANEL,
            fg=BridgeTheme.TEXT,
            font=("Microsoft YaHei UI", 10, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=10, pady=(8, 4))
        self.gesture_label = tk.Label(gesture_panel, bg=BridgeTheme.PANEL, bd=0, anchor="center")
        self.gesture_label.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

    def _build_speech_page(self) -> None:
        self.speech_page.grid_columnconfigure(0, weight=1)
        self.speech_page.grid_rowconfigure(1, weight=4)
        self.speech_page.grid_rowconfigure(2, weight=0)

        toolbar_card, toolbar_body = create_card(
            self.speech_page,
            "模式二：健听人士 → 听障人士",
            subtitle="语音输入 -> ASR（语音识别）-> 文本 -> 手语样本匹配 / 文本输出",
        )
        toolbar_card.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self._build_speech_toolbar_v2(toolbar_body)

        content = tk.PanedWindow(self.speech_page, orient=tk.HORIZONTAL, sashrelief=tk.FLAT, bg=BridgeTheme.BG, bd=0)
        content.grid(row=1, column=0, sticky="nsew")

        left_panel = tk.Frame(content, bg=BridgeTheme.BG)
        right_panel = tk.Frame(content, bg=BridgeTheme.BG)
        content.add(left_panel, minsize=760, stretch="always")
        content.add(right_panel, minsize=980)

        left_panel.grid_columnconfigure(0, weight=1)
        left_panel.grid_rowconfigure(0, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)
        right_panel.grid_rowconfigure(0, weight=1)

        result_card, result_body = create_card(
            left_panel,
            "文本与匹配结果",
            subtitle="文本桥接输入、语音识别结果和样本匹配信息。",
        )
        result_card.grid(row=0, column=0, sticky="nsew")
        self._build_speech_result_panel(result_body)

        preview_card, preview_body = create_card(
            right_panel,
            "手语样本预览",
            subtitle="当前最佳匹配样本的逐帧播放预览，默认显示第一帧，可手动播放。",
        )
        preview_card.grid(row=0, column=0, sticky="nsew")
        preview_body.grid_columnconfigure(0, weight=1)
        preview_body.grid_rowconfigure(0, weight=1)
        match_panel = tk.Frame(preview_body, bg=BridgeTheme.PANEL, height=760, highlightbackground=BridgeTheme.BORDER, highlightthickness=1)
        match_panel.grid(row=0, column=0, sticky="nsew")
        match_panel.grid_propagate(False)
        match_panel.grid_columnconfigure(0, weight=1)
        match_panel.grid_rowconfigure(0, weight=1)
        self.match_label = tk.Label(match_panel, bg=BridgeTheme.PANEL, bd=0, anchor="center")
        self.match_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        log_card, log_body = create_card(
            self.speech_page,
            "模式二日志",
            subtitle="语音到文本 / 手语样本的执行日志。日志同样会打印到 PyCharm 运行窗口。",
        )
        log_card.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.speech_log_text = scrolledtext.ScrolledText(log_body, font=("Consolas", 9), height=5, wrap=tk.WORD, relief=tk.FLAT)
        self.speech_log_text.pack(fill=tk.BOTH, expand=True)

    def _build_speech_toolbar(self, parent: tk.Widget) -> None:
        row = tk.Frame(parent, bg=BridgeTheme.CARD)
        row.pack(fill=tk.X)
        buttons = [
            ("导入语音文件", self._run_speech_file, "选择音频文件并执行 ASR（语音识别）。", "voice"),
            ("逐帧播放手语", self._toggle_match_playback, "对模式二当前匹配到的手语图片序列进行逐帧播放。", "hand"),
            ("打开 ASR 子模块", self._open_asr_module, "打开独立的 ASR（语音识别）界面。", "voice"),
            ("打开 TTS 子模块", self._open_tts_module, "打开独立的 TTS（语音合成）界面。", "voice"),
            ("打开手语匹配子模块", self._open_sign_match_module, "打开独立的文本到手语样本匹配界面。", "bridge"),
        ]
        for text, command, tip, icon_key in buttons:
            btn = tk.Button(
                row,
                text=text,
                image=self._icon_images.get(icon_key),
                compound=tk.LEFT,
                command=command,
                bg=BridgeTheme.PRIMARY,
                fg="white",
                relief=tk.FLAT,
                padx=10,
                pady=7,
                cursor="hand2",
                font=("Microsoft YaHei UI", 9, "bold"),
            )
            btn.pack(side=tk.LEFT, padx=(0, 10))
            add_tooltip(btn, tip)

    def _build_speech_toolbar_main(self, parent: tk.Widget) -> None:
        row = tk.Frame(parent, bg=BridgeTheme.CARD)
        row.pack(fill=tk.X)
        buttons = [
            ("导入语音文件", self._run_speech_file, "选择音频文件并执行 ASR（语音识别）。", "voice"),
            ("麦克风实时", self._run_speech_microphone, "使用麦克风实时采集语音并执行 ASR（语音识别）。", "voice"),
            ("逐帧播放手语", self._toggle_match_playback, "对模式二匹配到的手语图片序列进行逐帧播放。", "hand"),
        ]
        for text, command, tip, icon_key in buttons:
            btn = tk.Button(
                row,
                text=text,
                image=self._icon_images.get(icon_key),
                compound=tk.LEFT,
                command=command,
                bg=BridgeTheme.PRIMARY,
                fg="white",
                relief=tk.FLAT,
                padx=10,
                pady=7,
                cursor="hand2",
                font=("Microsoft YaHei UI", 9, "bold"),
            )
            btn.pack(side=tk.LEFT, padx=(0, 10))
            add_tooltip(btn, tip)

    def _build_speech_toolbar_v2(self, parent: tk.Widget) -> None:
        row = tk.Frame(parent, bg=BridgeTheme.CARD)
        row.pack(fill=tk.X)
        buttons = [
            ("导入语音文件", self._run_speech_file_v2, "选择音频文件并执行 ASR（语音识别）。", "voice"),
            ("麦克风实时", self._run_speech_microphone_v2, "使用麦克风实时采集语音并执行 ASR（语音识别）。", "voice"),
            ("逐帧播放手语", self._toggle_match_playback, "对模式二匹配到的手语图片序列进行逐帧播放。", "hand"),
        ]
        for text, command, tip, icon_key in buttons:
            btn = tk.Button(
                row,
                text=text,
                image=self._icon_images.get(icon_key),
                compound=tk.LEFT,
                command=command,
                bg=BridgeTheme.PRIMARY,
                fg="white",
                relief=tk.FLAT,
                padx=10,
                pady=7,
                cursor="hand2",
                font=("Microsoft YaHei UI", 9, "bold"),
            )
            btn.pack(side=tk.LEFT, padx=(0, 10))
            add_tooltip(btn, tip)

    def _build_speech_result_panel(self, parent: tk.Widget) -> None:
        tk.Label(parent, text="文本桥接输入", bg=BridgeTheme.CARD, fg=BridgeTheme.TEXT, font=("Microsoft YaHei UI", 11, "bold")).pack(anchor=tk.W)

        entry_row = tk.Frame(parent, bg=BridgeTheme.CARD)
        entry_row.pack(fill=tk.X, pady=(8, 12))
        self.manual_text = tk.Entry(entry_row, font=("Microsoft YaHei UI", 12))
        self.manual_text.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

        match_btn = tk.Button(
            entry_row,
            text="按文本匹配手语",
            command=self._run_text_to_sign,
            bg=BridgeTheme.SECONDARY,
            fg=BridgeTheme.TEXT,
            relief=tk.FLAT,
            padx=14,
            pady=10,
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        match_btn.pack(side=tk.LEFT)
        add_tooltip(match_btn, "如果已经有文本，可以直接匹配最接近的手语样本。")

        self.speech_result_text = scrolledtext.ScrolledText(parent, font=("Consolas", 10), wrap=tk.WORD, relief=tk.FLAT)
        self.speech_result_text.pack(fill=tk.BOTH, expand=True)

    def _switch_mode(self, mode: str) -> None:
        self.mode_var.set(mode)
        if mode == "sign_to_speech":
            self.sign_page.tkraise()
            self._set_switch_style(active=self.sign_mode_btn, inactive=self.speech_mode_btn)
            self.status_var.set("当前模式：听障人士 -> 健听人士。请导入手语视频或图片序列。")
        else:
            self.speech_page.tkraise()
            self._set_switch_style(active=self.speech_mode_btn, inactive=self.sign_mode_btn)
            self.status_var.set("当前模式：健听人士 -> 听障人士。请导入语音文件或输入文字。")

    def _set_switch_style(self, *, active: tk.Button, inactive: tk.Button) -> None:
        active.configure(bg=BridgeTheme.PRIMARY, fg="white")
        inactive.configure(bg=BridgeTheme.CARD, fg=BridgeTheme.TEXT)

    def _resolve_preview_size(self, label: tk.Label, fallback: tuple[int, int]) -> tuple[int, int]:
        self.root.update_idletasks()
        width = label.winfo_width() if label.winfo_width() > 96 else fallback[0]
        height = label.winfo_height() if label.winfo_height() > 96 else fallback[1]
        return width, height

    def _fit_bgr_to_canvas(self, frame_bgr, size: tuple[int, int]) -> ImageTk.PhotoImage:
        target_w, target_h = size
        image = Image.fromarray(frame_bgr[:, :, ::-1]).convert("RGB")
        src_w, src_h = image.size
        scale = min(target_w / max(src_w, 1), target_h / max(src_h, 1))
        resized = image.resize((max(1, int(src_w * scale)), max(1, int(src_h * scale))), Image.LANCZOS)
        canvas = Image.new("RGB", size, BridgeTheme.PANEL)
        offset_x = (target_w - resized.width) // 2
        offset_y = (target_h - resized.height) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return ImageTk.PhotoImage(canvas)

    def _set_preview(self, label: tk.Label, frame_bgr, slot: str, size: tuple[int, int]) -> None:
        photo = self._fit_bgr_to_canvas(frame_bgr, self._resolve_preview_size(label, size))
        label.configure(image=photo)
        if slot == "source":
            self._source_photo = photo
        elif slot == "gesture":
            self._gesture_photo = photo
        else:
            self._match_photo = photo

    def _append_sign_log(self, message: str) -> None:
        self.sign_log_text.insert(tk.END, message + "\n")
        self.sign_log_text.see(tk.END)
        print(message, flush=True)

    def _append_speech_log(self, message: str) -> None:
        self.speech_log_text.insert(tk.END, message + "\n")
        self.speech_log_text.see(tk.END)
        print(message, flush=True)

    def _print_sign_console_report(self, artifacts, tts_line: str) -> None:
        print("===== SignSpeechBridge Mode1 =====", flush=True)
        print(f"Gloss（手语词序）: {artifacts.gloss_text or '(空)'}", flush=True)
        print(f"翻译文本: {artifacts.translation_text or '(空)'}", flush=True)
        print("分支翻译结果:", flush=True)
        for name, value in artifacts.stream_translations.items():
            print(f"[{name}] {value}", flush=True)
        print("运行说明:", flush=True)
        for note in artifacts.notes:
            print(f"- {note}", flush=True)
        print(tts_line, flush=True)
        print("==================================", flush=True)

    def _print_speech_console_report(self, text: str, lines: list[str]) -> None:
        print("===== SignSpeechBridge Mode2 =====", flush=True)
        print(f"文本内容: {text or '(空)'}", flush=True)
        for line in lines:
            print(line, flush=True)
        print("==================================", flush=True)

    def _prepare_playback_from_paths(self, paths: list[str], max_frames: int = 160) -> None:
        self._stop_playback()
        self._playback_frames_bgr = []
        for path in paths[:max_frames]:
            frame = cv2.imread(path)
            if frame is not None:
                self._playback_frames_bgr.append(frame)
        self._playback_index = 0
        if self._playback_frames_bgr:
            self._set_preview(self.source_label, self._playback_frames_bgr[0], "source", (980, 700))

    def _toggle_playback(self) -> None:
        if not self._playback_frames_bgr:
            messagebox.showinfo("暂无可播放序列", "请先导入图片序列或图片文件夹。")
            return
        if self._playback_running:
            self._stop_playback()
            self.status_var.set("逐帧播放已暂停。")
        else:
            self._playback_running = True
            self.status_var.set("正在逐帧播放图片序列。")
            self._advance_playback()

    def _advance_playback(self) -> None:
        if not self._playback_running or not self._playback_frames_bgr:
            return
        frame = self._playback_frames_bgr[self._playback_index]
        self._set_preview(self.source_label, frame, "source", (980, 700))
        self._playback_index = (self._playback_index + 1) % len(self._playback_frames_bgr)
        self._playback_job = self.root.after(self.playback_speed_var.get(), self._advance_playback)

    def _stop_playback(self) -> None:
        self._playback_running = False
        if self._playback_job is not None:
            self.root.after_cancel(self._playback_job)
            self._playback_job = None

    def _prepare_match_playback(self, frame_paths: list[Path], max_frames: int = 180) -> None:
        self._stop_match_playback()
        self._match_playback_frames_bgr = []
        for path in frame_paths[:max_frames]:
            frame = cv2.imread(str(path))
            if frame is not None:
                self._match_playback_frames_bgr.append(frame)
        self._match_playback_index = 0
        if self._match_playback_frames_bgr:
            self._set_preview(self.match_label, self._match_playback_frames_bgr[0], "match", (1100, 780))

    def _toggle_match_playback(self) -> None:
        if not self._match_playback_frames_bgr:
            messagebox.showinfo("暂无可播放样本", "请先在模式二中完成文本到手语样本匹配。")
            return
        if self._match_playback_running:
            self._stop_match_playback()
            self.status_var.set("模式二手语样本的逐帧播放已暂停。")
        else:
            self._match_playback_running = True
            self.status_var.set("正在逐帧播放模式二的手语样本序列。")
            self._advance_match_playback()

    def _advance_match_playback(self) -> None:
        if not self._match_playback_running or not self._match_playback_frames_bgr:
            return
        frame = self._match_playback_frames_bgr[self._match_playback_index]
        self._set_preview(self.match_label, frame, "match", (1100, 780))
        self._match_playback_index = (self._match_playback_index + 1) % len(self._match_playback_frames_bgr)
        self._match_playback_job = self.root.after(self.playback_speed_var.get(), self._advance_match_playback)

    def _stop_match_playback(self) -> None:
        self._match_playback_running = False
        if self._match_playback_job is not None:
            self.root.after_cancel(self._match_playback_job)
            self._match_playback_job = None

    def _replay_tts_audio(self) -> None:
        if self._last_tts_result is None:
            messagebox.showinfo("暂无语音结果", "请先执行一次模式一的语音输出。")
            return
        try:
            notes = self.tts_service.play_audio_file(self._last_tts_result.audio_path)
            self._append_sign_log("重新播放语音成功。")
            for note in notes:
                self._append_sign_log(f"- {note}")
            self.status_var.set("已重新播放最近一次语音结果。")
        except Exception as exc:
            messagebox.showerror("语音播放失败", str(exc))

    def _run_sign_video(self) -> None:
        self._stop_playback()
        self._stop_match_playback()
        path = filedialog.askopenfilename(filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        self.status_var.set(f"正在处理手语视频: {os.path.basename(path)}")
        self._append_sign_log(f"导入手语视频: {path}")
        artifacts = self.slrt_service.run_video(path)
        self._present_sign_result(artifacts, sequence_paths=[])

    def _run_sign_camera(self) -> None:
        self._stop_playback()
        self._stop_match_playback()
        self.status_var.set("正在处理摄像头实时输入，请在弹出窗口中采集并结束。")
        self._append_sign_log("启动摄像头实时手语处理。")
        try:
            artifacts = self.slrt_service.run_camera()
        except Exception as exc:
            messagebox.showerror("摄像头处理失败", str(exc))
            self._append_sign_log(f"摄像头处理失败: {exc}")
            return
        self._present_sign_result(artifacts, sequence_paths=[])

    def _run_sign_image_sequence(self) -> None:
        paths = list(filedialog.askopenfilenames(filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp")]))
        if not paths:
            return
        self._prepare_playback_from_paths(paths)
        self.status_var.set(f"正在处理手语图片序列: {os.path.basename(paths[0])} 等 {len(paths)} 张")
        self._append_sign_log(f"导入图片序列，共 {len(paths)} 张。")
        artifacts = self.slrt_service.run_image_sequence(paths)
        self._present_sign_result(artifacts, sequence_paths=paths)

    def _run_sign_image_folder(self) -> None:
        folder = filedialog.askdirectory()
        if not folder:
            return
        paths = sorted(str(path) for path in Path(folder).glob("*.jpg"))
        if not paths:
            messagebox.showwarning("空文件夹", "该文件夹中未找到 `.jpg` 图片。")
            return
        self._prepare_playback_from_paths(paths)
        self.status_var.set(f"正在处理图片文件夹序列: {os.path.basename(folder)}")
        self._append_sign_log(f"导入图片文件夹: {folder}，共 {len(paths)} 张。")
        artifacts = self.slrt_service.run_image_folder(folder)
        self._present_sign_result(artifacts, sequence_paths=paths)

    def _present_sign_result(self, artifacts, sequence_paths: list[str]) -> None:
        if not sequence_paths:
            self._set_preview(self.source_label, artifacts.source_preview_bgr, "source", (980, 700))
        self._set_preview(self.gesture_label, artifacts.gesture_preview_bgr, "gesture", (980, 700))

        translation = artifacts.translation_text or ""
        tts_line = "TTS（语音合成）已关闭。"
        self._last_tts_result = None
        if self.audio_output_var.get() and translation:
            try:
                self._last_tts_result = self.tts_service.synthesize(translation, stem="live_tts")
                try:
                    play_notes = self.tts_service.play_audio_file(self._last_tts_result.audio_path)
                    self._last_tts_result.notes.extend(play_notes)
                    tts_line = f"TTS（语音合成）已播放，音频文件: {self._last_tts_result.audio_path}"
                except Exception as play_exc:
                    tts_line = f"TTS（语音合成）已生成音频，但自动播放失败: {play_exc}"
            except Exception as exc:
                tts_line = f"TTS（语音合成）播放失败: {exc}"

        lines = [
            f"Gloss（手语词序）: {artifacts.gloss_text or '(空)'}",
            f"翻译文本: {translation or '(空)'}",
            "",
            "分支翻译结果:",
        ]
        lines.extend(f"[{name}] {value}" for name, value in artifacts.stream_translations.items())
        lines.extend(["", tts_line, "", "运行说明:"])
        lines.extend(f"- {note}" for note in artifacts.notes)

        self.sign_result_text.delete("1.0", tk.END)
        if self.text_output_var.get():
            self.sign_result_text.insert(tk.END, "\n".join(lines))
        else:
            self.sign_result_text.insert(tk.END, tts_line)

        self.manual_text.delete(0, tk.END)
        self.manual_text.insert(0, translation)
        self._last_sign_summary = translation
        self._append_sign_log(f"模式一完成: {translation or '(空)'}")
        self.status_var.set("模式一处理完成。可以逐帧播放图片序列，也可以点击“重复播放语音”。")
        self._print_sign_console_report(artifacts, tts_line)

    def _run_speech_file(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("音频文件", "*.wav *.mp3 *.m4a *.flac")])
        if not path:
            return
        self.status_var.set(f"正在处理语音文件: {os.path.basename(path)}")
        self._append_speech_log(f"导入语音文件: {path}")
        try:
            asr_result = self.asr_service.transcribe_file(path)
        except Exception as exc:
            messagebox.showerror("ASR（语音识别）失败", str(exc))
            return
        self.manual_text.delete(0, tk.END)
        self.manual_text.insert(0, asr_result.text)
        self._append_speech_log(f"ASR（语音识别）完成: {asr_result.text or '(空)'}")
        self._present_speech_result(asr_result.text, asr_result.notes)

    def _run_speech_microphone(self) -> None:
        duration_sec = simpledialog.askinteger(
            "麦克风录音时长",
            "请输入录音时长（秒）：",
            parent=self.root,
            minvalue=2,
            maxvalue=60,
            initialvalue=6,
        )
        if duration_sec is None:
            return

        self.status_var.set(f"正在使用麦克风采集语音（{duration_sec}秒）...")
        self._append_speech_log(f"麦克风采集开始：{duration_sec} 秒。")
        try:
            audio_path = self._record_microphone_to_wav(duration_sec=duration_sec)
            self._append_speech_log(f"麦克风采集完成：{audio_path}")
        except Exception as exc:
            messagebox.showerror("麦克风录音失败", str(exc))
            self._append_speech_log(f"麦克风录音失败: {exc}")
            return

        self.status_var.set("正在进行 ASR（语音识别）...")
        try:
            asr_result = self.asr_service.transcribe_file(str(audio_path))
        except Exception as exc:
            messagebox.showerror("ASR（语音识别）失败", str(exc))
            self._append_speech_log(f"ASR（语音识别）失败: {exc}")
            return

        self.manual_text.delete(0, tk.END)
        self.manual_text.insert(0, asr_result.text)
        self._append_speech_log(f"ASR（语音识别）完成: {asr_result.text or '(空)'}")
        self._present_speech_result(asr_result.text, asr_result.notes + [f"麦克风录音文件: {audio_path}"])

    def _run_speech_file_v2(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.m4a *.flac")])
        if not path:
            return
        self.status_var.set(f"Processing audio file: {os.path.basename(path)}")
        self._append_speech_log(f"Import audio file: {path}")
        try:
            asr_result = self.asr_service.transcribe_file(path)
        except Exception as exc:
            messagebox.showerror("ASR Failed", str(exc))
            return
        asr_text = self._postprocess_asr_text_v2(asr_result.text)
        self.manual_text.delete(0, tk.END)
        self.manual_text.insert(0, asr_text)
        self._append_speech_log(f"ASR done: {asr_text or '(empty)'}")
        self._present_speech_result(asr_text, asr_result.notes + [f"ASR raw: {asr_result.text or '(empty)'}"])

    def _run_speech_microphone_v2(self) -> None:
        duration_sec = simpledialog.askinteger(
            "Mic Duration",
            "Input duration (seconds):",
            parent=self.root,
            minvalue=2,
            maxvalue=60,
            initialvalue=6,
        )
        if duration_sec is None:
            return

        self.status_var.set(f"Capturing microphone audio ({duration_sec}s)...")
        self._append_speech_log(f"Mic capture started: {duration_sec}s")
        try:
            audio_path = self._record_microphone_to_wav(duration_sec=duration_sec)
            self._append_speech_log(f"Mic capture done: {audio_path}")
        except Exception as exc:
            messagebox.showerror("Mic Record Failed", str(exc))
            self._append_speech_log(f"Mic record failed: {exc}")
            return

        self.status_var.set("Running ASR...")
        try:
            asr_result = self.asr_service.transcribe_file(str(audio_path))
        except Exception as exc:
            messagebox.showerror("ASR Failed", str(exc))
            self._append_speech_log(f"ASR failed: {exc}")
            return

        asr_text = self._postprocess_asr_text_v2(asr_result.text)
        self.manual_text.delete(0, tk.END)
        self.manual_text.insert(0, asr_text)
        self._append_speech_log(f"ASR done: {asr_text or '(empty)'}")
        self._present_speech_result(
            asr_text,
            asr_result.notes + [f"Mic audio: {audio_path}", f"ASR raw: {asr_result.text or '(empty)'}"],
        )

    def _postprocess_asr_text_v2(self, text: str) -> str:
        value = (text or "").strip()
        while value and value[-1] in "。！？!?,，；;":
            value = value[:-1].strip()
        try:
            value = self.sign_match_service._to_simplified_text(value)  # type: ignore[attr-defined]
        except Exception:
            pass
        return value

    def _record_microphone_to_wav(self, duration_sec: int, sample_rate: int = 16000) -> Path:
        try:
            import numpy as np  # type: ignore
            import sounddevice as sd  # type: ignore
            import wave
        except Exception as exc:
            raise RuntimeError("需要安装 `sounddevice` 和 `numpy` 才能使用麦克风实时语音功能。") from exc

        frame_count = int(duration_sec * sample_rate)
        recording = sd.rec(frame_count, samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()

        audio_float = recording.reshape(-1)
        audio_int16 = (np.clip(audio_float, -1.0, 1.0) * 32767).astype(np.int16)

        output_path = BRIDGE_OUTPUT_DIR / "live_mic.wav"
        with wave.open(str(output_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(audio_int16.tobytes())
        return output_path

    def _run_text_to_sign(self) -> None:
        text = self._postprocess_asr_text_v2(self.manual_text.get().strip())
        self.manual_text.delete(0, tk.END)
        self.manual_text.insert(0, text)
        self._present_speech_result(text, ["直接使用文本输入进行手语样本匹配。"])

    def _present_speech_result(self, text: str, notes: list[str]) -> None:
        normalized_text = self._postprocess_asr_text_v2(text)
        if normalized_text != (text or "").strip():
            notes = notes + [f"Normalized text: {normalized_text or '(empty)'}"]
        matches = self.sign_match_service.search(normalized_text)
        text = normalized_text
        lines = [f"文本内容: {text or '(空)'}", "", "执行日志:"]
        lines.extend(f"- {note}" for note in notes)
        if matches:
            best = matches[0]
            lines.extend(
                [
                    "",
                    f"最佳匹配文本: {best.text}",
                    f"最佳匹配 Gloss（手语词序）: {best.gloss}",
                    f"样本编号: {best.sample_name}",
                    f"匹配分数: {best.score:.3f}",
                ]
            )
            self._show_match_preview(Path(best.frame_dir))
        else:
            lines.extend(["", "未找到可用的手语样本。"])
            self._stop_match_playback()

        self.speech_result_text.delete("1.0", tk.END)
        self.speech_result_text.insert(tk.END, "\n".join(lines))
        self._last_speech_summary = normalized_text
        self.status_var.set("模式二处理完成。")
        self._append_speech_log(f"模式二完成: {text or '(空)'}")
        self._print_speech_console_report(normalized_text, lines)

    def _show_match_preview(self, frame_dir: Path) -> None:
        frame_paths = sorted(frame_dir.glob("*.jpg"))
        if not frame_paths:
            self.match_label.configure(text="未找到手语样本帧", image="", fg=BridgeTheme.MUTED)
            return
        self._prepare_match_playback(frame_paths)

    def _open_slrt_module(self) -> None:
        self._open_child("SLRT（手语识别与翻译）子模块", "slrt_runtime_v2.app", "SLRTRuntimeApp")

    def _open_asr_module(self) -> None:
        self._open_child("ASR（语音识别）子模块", "asr_faster_whisper_v1.app", "ASRApp")

    def _open_tts_module(self) -> None:
        self._open_child("TTS（语音合成）子模块", "tts_edge_v1.app", "TTSApp")

    def _open_sign_match_module(self) -> None:
        self._open_child("文字到手语样本匹配子模块", "text_to_sign_match_v1.app", "SignMatchApp")

    def _open_child(self, title: str, module_name: str, class_name: str) -> None:
        module = __import__(module_name, fromlist=[class_name])
        child_cls = getattr(module, class_name)
        window = tk.Toplevel(self.root)
        child_cls(window)
        window.focus_set()
        self.status_var.set(f"已打开{title}。")


if __name__ == "__main__":
    root = tk.Tk()
    SignSpeechBridgeApp(root)
    root.mainloop()
