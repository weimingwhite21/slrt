import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

import cv2
from PIL import Image, ImageTk

from gui_inference import InferenceArtifacts, TwoStreamSLTService


class SignLanguageTranslatorGUI:
    BG_COLOR = "#f3ede2"
    CARD_BG = "#fffdf8"
    ACCENT = "#184e4a"
    ACCENT_SOFT = "#d7ebe7"
    TEXT_MAIN = "#1f2a2a"
    TEXT_MUTED = "#5d6a67"
    BUTTON_PRIMARY = "#1f6f68"
    BUTTON_SECONDARY = "#dbe7e4"
    BUTTON_CLEAR = "#ead8c4"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("TwoStream 手语识别与翻译")
        self.root.geometry("1520x940")
        self.root.minsize(1320, 820)
        self.root.configure(bg=self.BG_COLOR)

        self.service = TwoStreamSLTService(project_root=os.path.dirname(os.path.abspath(__file__)))
        self._current_source_photo = None
        self._current_gesture_photo = None
        self._busy = False

        self.status_var = tk.StringVar(value="等待选择输入源。优先使用视频或图片序列，最接近连续手语识别场景。")

        self._build_layout()

    def _build_layout(self) -> None:
        self._build_header()
        self._build_controls()
        self._build_content()
        self._write_placeholder()

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=self.ACCENT, height=110)
        header.pack(fill=tk.X, padx=18, pady=(18, 10))
        header.pack_propagate(False)

        title = tk.Label(
            header,
            text="TwoStream 手语翻译工作台",
            bg=self.ACCENT,
            fg="#f8f6f1",
            font=("Microsoft YaHei UI", 24, "bold"),
        )
        title.pack(anchor=tk.W, padx=24, pady=(18, 4))

        subtitle = tk.Label(
            header,
            text="按原始时序输入逻辑组织视频或连续帧，展示 Gloss、翻译结果与手势可视化。",
            bg=self.ACCENT,
            fg="#d9ebe7",
            font=("Microsoft YaHei UI", 11),
        )
        subtitle.pack(anchor=tk.W, padx=24)

    def _build_controls(self) -> None:
        controls = tk.Frame(self.root, bg=self.BG_COLOR)
        controls.pack(fill=tk.X, padx=18, pady=(0, 10))

        left_group = tk.Frame(controls, bg=self.BG_COLOR)
        left_group.pack(side=tk.LEFT)

        self._make_button(left_group, "单张图片", self._choose_single_image, self.BUTTON_SECONDARY, self.TEXT_MAIN).pack(side=tk.LEFT, padx=(0, 10))
        self._make_button(left_group, "多张图片序列", self._choose_image_sequence, self.BUTTON_PRIMARY, "#ffffff").pack(side=tk.LEFT, padx=(0, 10))
        self._make_button(left_group, "图片文件夹序列", self._choose_image_folder, self.BUTTON_PRIMARY, "#ffffff").pack(side=tk.LEFT, padx=(0, 10))
        self._make_button(left_group, "选择视频", self._choose_video, self.BUTTON_PRIMARY, "#ffffff").pack(side=tk.LEFT, padx=(0, 10))
        self._make_button(left_group, "摄像头采集", self._capture_camera, self.BUTTON_SECONDARY, self.TEXT_MAIN).pack(side=tk.LEFT, padx=(0, 10))
        self._make_button(left_group, "清空结果", self._clear_output, self.BUTTON_CLEAR, self.TEXT_MAIN).pack(side=tk.LEFT)

        status_card = tk.Frame(controls, bg=self.CARD_BG, highlightbackground="#d9d2c7", highlightthickness=1)
        status_card.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(20, 0))
        tk.Label(
            status_card,
            textvariable=self.status_var,
            bg=self.CARD_BG,
            fg=self.TEXT_MUTED,
            anchor="w",
            justify="left",
            font=("Microsoft YaHei UI", 10),
            padx=16,
            pady=14,
        ).pack(fill=tk.X)

    def _build_content(self) -> None:
        content = tk.Frame(self.root, bg=self.BG_COLOR)
        content.pack(fill=tk.BOTH, expand=True, padx=18, pady=(0, 18))
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=1)
        content.grid_columnconfigure(2, weight=1)
        content.grid_rowconfigure(0, weight=1)
        content.grid_rowconfigure(1, weight=0)

        self.source_label = self._create_image_card(content, "输入预览", 0, 0)
        self.gesture_label = self._create_image_card(content, "手势提取预览", 0, 1)
        self.result_text = self._create_text_card(content, "识别与翻译结果", 0, 2, height=24)
        self.note_text = self._create_text_card(content, "运行日志", 1, 0, columnspan=3, height=10)

    def _create_image_card(self, parent: tk.Widget, title: str, row: int, column: int) -> tk.Label:
        card = tk.Frame(parent, bg=self.CARD_BG, highlightbackground="#d9d2c7", highlightthickness=1)
        card.grid(row=row, column=column, sticky="nsew", padx=(0 if column == 0 else 10, 0), pady=(0, 10))
        if column < 2:
            parent.grid_columnconfigure(column, weight=1)
        parent.grid_rowconfigure(row, weight=1)

        header = tk.Frame(card, bg=self.CARD_BG)
        header.pack(fill=tk.X, padx=16, pady=(14, 8))
        tk.Label(header, text=title, bg=self.CARD_BG, fg=self.TEXT_MAIN, font=("Microsoft YaHei UI", 14, "bold")).pack(anchor=tk.W)
        tk.Frame(card, bg=self.ACCENT_SOFT, height=3).pack(fill=tk.X, padx=16)

        label = tk.Label(card, bg="#f7f4ed", bd=0)
        label.pack(fill=tk.BOTH, expand=True, padx=16, pady=16)
        return label

    def _create_text_card(self, parent: tk.Widget, title: str, row: int, column: int, columnspan: int = 1, height: int = 18) -> scrolledtext.ScrolledText:
        card = tk.Frame(parent, bg=self.CARD_BG, highlightbackground="#d9d2c7", highlightthickness=1)
        card.grid(row=row, column=column, columnspan=columnspan, sticky="nsew", padx=(0 if column == 0 else 10, 0), pady=(0, 10))

        header = tk.Frame(card, bg=self.CARD_BG)
        header.pack(fill=tk.X, padx=16, pady=(14, 8))
        tk.Label(header, text=title, bg=self.CARD_BG, fg=self.TEXT_MAIN, font=("Microsoft YaHei UI", 14, "bold")).pack(anchor=tk.W)
        tk.Frame(card, bg=self.ACCENT_SOFT, height=3).pack(fill=tk.X, padx=16)

        widget = scrolledtext.ScrolledText(
            card,
            wrap=tk.WORD,
            font=("Consolas", 10),
            height=height,
            bg="#fffdfa",
            fg=self.TEXT_MAIN,
            insertbackground=self.TEXT_MAIN,
            relief=tk.FLAT,
            borderwidth=0,
            padx=12,
            pady=12,
        )
        widget.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
        return widget

    def _make_button(self, parent: tk.Widget, text: str, command, bg: str, fg: str) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            font=("Microsoft YaHei UI", 10, "bold"),
            relief=tk.FLAT,
            padx=16,
            pady=10,
            cursor="hand2",
            borderwidth=0,
        )

    def _write_placeholder(self) -> None:
        placeholder = (
            "推荐输入方式\n"
            "1. 视频：最适合连续手语识别与翻译。\n"
            "2. 多张图片序列：选择连续帧图片，按时序序列处理。\n"
            "3. 图片文件夹序列：适合直接读取数据集帧目录。\n"
            "4. 单张图片：只适合作为静态预览，不代表连续手语翻译能力。\n\n"
            "当前显示内容\n"
            "- Gloss 识别结果\n"
            "- 集成翻译结果\n"
            "- video / keypoint / joint 三路翻译对比\n"
            "- 控制台与运行日志同步输出\n\n"
            "说明：当前 GUI 只使用视觉信息，不读取字幕，也不使用 OCR。\n"
        )
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, placeholder)
        self.note_text.delete("1.0", tk.END)
        self._append_log("界面已初始化。")

    def _set_busy(self, busy: bool, status: str) -> None:
        self._busy = busy
        self.status_var.set(status)

    def _append_log(self, message: str) -> None:
        self.note_text.insert(tk.END, message + "\n")
        self.note_text.see(tk.END)
        print(message, flush=True)

    def _print_result_to_console(self, artifacts: InferenceArtifacts) -> None:
        print("===== GUI Inference Result =====", flush=True)
        print(f"Gloss 识别结果: {artifacts.gloss_text or '(空)'}", flush=True)
        print(f"集成翻译结果: {artifacts.translation_text or '(空)'}", flush=True)
        print("分支翻译结果:", flush=True)
        for stream_name, translation in artifacts.stream_translations.items():
            print(f"[{stream_name}] {translation}", flush=True)
        print("运行日志:", flush=True)
        for note in artifacts.notes:
            print(f"- {note}", flush=True)
        print("==============================", flush=True)

    def _choose_single_image(self) -> None:
        if self._busy:
            return
        file_path = filedialog.askopenfilename(
            title="选择单张图片",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")],
        )
        if file_path:
            self._run_async(lambda: self.service.run_on_image(file_path), f"正在处理单张图片: {os.path.basename(file_path)}")

    def _choose_image_sequence(self) -> None:
        if self._busy:
            return
        file_paths = filedialog.askopenfilenames(
            title="选择多张连续图片",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")],
        )
        if file_paths:
            label = os.path.basename(file_paths[0]) if len(file_paths) == 1 else f"{os.path.basename(file_paths[0])} 等 {len(file_paths)} 张"
            self._run_async(lambda: self.service.run_on_image_sequence(list(file_paths)), f"正在处理图片序列: {label}")

    def _choose_image_folder(self) -> None:
        if self._busy:
            return
        folder_path = filedialog.askdirectory(title="选择图片文件夹序列")
        if folder_path:
            self._run_async(lambda: self.service.run_on_image_folder(folder_path), f"正在处理图片文件夹序列: {os.path.basename(folder_path)}")

    def _choose_video(self) -> None:
        if self._busy:
            return
        file_path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")],
        )
        if file_path:
            self._run_async(lambda: self.service.run_on_video(file_path), f"正在处理视频: {os.path.basename(file_path)}")

    def _capture_camera(self) -> None:
        if self._busy:
            return
        self._run_async(lambda: self.service.run_on_camera_clip(), "正在采集摄像头片段并推理...")

    def _run_async(self, task, busy_message: str) -> None:
        self._set_busy(True, busy_message)
        self._append_log(busy_message)

        def worker() -> None:
            try:
                artifacts = task()
                self.root.after(0, self._on_success, artifacts)
            except Exception as exc:
                self.root.after(0, self._on_error, exc)

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, artifacts: InferenceArtifacts) -> None:
        self._set_busy(False, "推理完成。可以继续选择新的输入源。")
        self._update_preview(self.source_label, artifacts.source_preview_bgr, is_source=True)
        self._update_preview(self.gesture_label, artifacts.gesture_preview_bgr, is_source=False)

        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, f"Gloss 识别结果:\n{artifacts.gloss_text or '(空)'}\n\n")
        self.result_text.insert(tk.END, f"集成翻译结果:\n{artifacts.translation_text or '(空)'}\n\n")
        self.result_text.insert(tk.END, "分支翻译结果:\n")
        for stream_name, translation in artifacts.stream_translations.items():
            self.result_text.insert(tk.END, f"[{stream_name}] {translation}\n")

        self._append_log("推理完成。")
        for note in artifacts.notes:
            self._append_log(f"- {note}")
        self._print_result_to_console(artifacts)

    def _on_error(self, exc: Exception) -> None:
        self._set_busy(False, "处理失败，请检查日志或重新选择输入。")
        self._append_log(f"错误: {exc}")
        messagebox.showerror("运行失败", str(exc))

    def _update_preview(self, target: tk.Label, image_bgr, is_source: bool) -> None:
        display = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(display)
        pil_image.thumbnail((460, 460))
        photo = ImageTk.PhotoImage(pil_image)
        target.configure(image=photo)
        if is_source:
            self._current_source_photo = photo
        else:
            self._current_gesture_photo = photo

    def _clear_output(self) -> None:
        if self._busy:
            return
        self.source_label.configure(image="")
        self.gesture_label.configure(image="")
        self._current_source_photo = None
        self._current_gesture_photo = None
        self._write_placeholder()
        self.status_var.set("结果已清空。")


def main() -> None:
    root = tk.Tk()
    SignLanguageTranslatorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
