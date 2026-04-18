from __future__ import annotations

import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, scrolledtext

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image, ImageTk

from common_v1.ui_helpers import BridgeTheme, create_card
from slrt_runtime_v2.service import SLRTRuntimeService


class SLRTRuntimeApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SLRT Runtime v2")
        self.root.geometry("1380x880")
        self.root.configure(bg=BridgeTheme.BG)
        self.service = SLRTRuntimeService()
        self._source_photo = None
        self._gesture_photo = None
        self.status_var = tk.StringVar(value="选择视频、图片序列或文件夹，运行现有 TwoStream 后端。")
        self._build()

    def _build(self) -> None:
        top = tk.Frame(self.root, bg=BridgeTheme.BG)
        top.pack(fill=tk.X, padx=16, pady=16)
        tk.Label(top, text="SLRT Runtime v2", bg=BridgeTheme.BG, fg=BridgeTheme.TEXT, font=("Microsoft YaHei UI", 22, "bold")).pack(anchor=tk.W)
        tk.Label(top, textvariable=self.status_var, bg=BridgeTheme.BG, fg=BridgeTheme.MUTED, font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W, pady=(6, 0))

        actions = tk.Frame(self.root, bg=BridgeTheme.BG)
        actions.pack(fill=tk.X, padx=16)
        for label, command in (
            ("单张图片", self._run_image),
            ("多张图片序列", self._run_image_sequence),
            ("图片文件夹序列", self._run_image_folder),
            ("选择视频", self._run_video),
            ("摄像头采集", self._run_camera),
        ):
            tk.Button(actions, text=label, command=command, bg=BridgeTheme.PRIMARY, fg="white", relief=tk.FLAT, padx=14, pady=10).pack(side=tk.LEFT, padx=(0, 10))

        content = tk.Frame(self.root, bg=BridgeTheme.BG)
        content.pack(fill=tk.BOTH, expand=True, padx=16, pady=16)
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=1)
        content.grid_columnconfigure(2, weight=1)
        content.grid_rowconfigure(0, weight=1)

        source_card, source_body = create_card(content, "输入预览")
        source_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.source_label = tk.Label(source_body, bg=BridgeTheme.PANEL)
        self.source_label.pack(fill=tk.BOTH, expand=True)

        gesture_card, gesture_body = create_card(content, "关键点预览")
        gesture_card.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        self.gesture_label = tk.Label(gesture_body, bg=BridgeTheme.PANEL)
        self.gesture_label.pack(fill=tk.BOTH, expand=True)

        result_card, result_body = create_card(content, "结果")
        result_card.grid(row=0, column=2, sticky="nsew")
        self.result_text = scrolledtext.ScrolledText(result_body, font=("Consolas", 11), wrap=tk.WORD, relief=tk.FLAT)
        self.result_text.pack(fill=tk.BOTH, expand=True)

    def _set_preview(self, label: tk.Label, frame_bgr, slot: str) -> None:
        image = Image.fromarray(frame_bgr[:, :, ::-1]).resize((420, 420))
        photo = ImageTk.PhotoImage(image)
        label.configure(image=photo)
        if slot == "source":
            self._source_photo = photo
        else:
            self._gesture_photo = photo

    def _show_result(self, artifacts) -> None:
        self._set_preview(self.source_label, artifacts.source_preview_bgr, "source")
        self._set_preview(self.gesture_label, artifacts.gesture_preview_bgr, "gesture")
        lines = [
            f"Gloss: {artifacts.gloss_text or '(空)'}",
            f"Translation: {artifacts.translation_text or '(空)'}",
            "",
            "Notes:",
        ]
        lines.extend(f"- {note}" for note in artifacts.notes)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "\n".join(lines))

    def _run_image(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            self.status_var.set(f"正在处理单张图片: {os.path.basename(path)}")
            self._show_result(self.service.run_image(path))

    def _run_image_sequence(self) -> None:
        paths = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if paths:
            self.status_var.set(f"正在处理图片序列: {os.path.basename(paths[0])} 等 {len(paths)} 张")
            self._show_result(self.service.run_image_sequence(paths))

    def _run_image_folder(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self.status_var.set(f"正在处理图片文件夹: {os.path.basename(folder)}")
            self._show_result(self.service.run_image_folder(folder))

    def _run_video(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        if path:
            self.status_var.set(f"正在处理视频: {os.path.basename(path)}")
            self._show_result(self.service.run_video(path))

    def _run_camera(self) -> None:
        self.status_var.set("正在采集摄像头片段")
        self._show_result(self.service.run_camera())


if __name__ == "__main__":
    root = tk.Tk()
    SLRTRuntimeApp(root)
    root.mainloop()
