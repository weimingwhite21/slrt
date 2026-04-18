from __future__ import annotations

import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from asr_faster_whisper_v1.service import ASRService
from common_v1.ui_helpers import BridgeTheme, create_card


class ASRApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ASR Module v1")
        self.root.geometry("900x620")
        self.root.configure(bg=BridgeTheme.BG)
        self.service = ASRService()
        self.status_var = tk.StringVar(value="选择语音文件，转写中文文本。")
        self._build()

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=BridgeTheme.BG)
        header.pack(fill=tk.X, padx=16, pady=16)
        tk.Label(header, text="ASR 模块", bg=BridgeTheme.BG, fg=BridgeTheme.TEXT, font=("Microsoft YaHei UI", 22, "bold")).pack(anchor=tk.W)
        tk.Label(header, textvariable=self.status_var, bg=BridgeTheme.BG, fg=BridgeTheme.MUTED).pack(anchor=tk.W, pady=(6, 0))

        tk.Button(self.root, text="选择音频文件", command=self._run_asr, bg=BridgeTheme.PRIMARY, fg="white", relief=tk.FLAT, padx=16, pady=10).pack(anchor=tk.W, padx=16)

        card, body = create_card(self.root, "识别结果")
        card.pack(fill=tk.BOTH, expand=True, padx=16, pady=16)
        self.text_box = scrolledtext.ScrolledText(body, font=("Consolas", 11), wrap=tk.WORD, relief=tk.FLAT)
        self.text_box.pack(fill=tk.BOTH, expand=True)

    def _run_asr(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.mp3 *.m4a *.flac")])
        if not path:
            return
        self.status_var.set(f"正在识别: {os.path.basename(path)}")
        try:
            result = self.service.transcribe_file(path)
        except Exception as exc:
            messagebox.showerror("ASR 失败", str(exc))
            return
        lines = [f"文本: {result.text or '(空)'}", f"引擎: {result.engine}", "", "日志:"]
        lines.extend(f"- {note}" for note in result.notes)
        self.text_box.delete("1.0", tk.END)
        self.text_box.insert(tk.END, "\n".join(lines))
        self.status_var.set("语音识别完成。")


if __name__ == "__main__":
    root = tk.Tk()
    ASRApp(root)
    root.mainloop()
