from __future__ import annotations

import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, scrolledtext

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common_v1.ui_helpers import BridgeTheme, create_card
from tts_edge_v1.service import TTSService


class TTSApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("TTS Module v1")
        self.root.geometry("900x620")
        self.root.configure(bg=BridgeTheme.BG)
        self.service = TTSService()
        self.status_var = tk.StringVar(value="输入文本并合成语音。")
        self._build()

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=BridgeTheme.BG)
        header.pack(fill=tk.X, padx=16, pady=16)
        tk.Label(header, text="TTS 模块", bg=BridgeTheme.BG, fg=BridgeTheme.TEXT, font=("Microsoft YaHei UI", 22, "bold")).pack(anchor=tk.W)
        tk.Label(header, textvariable=self.status_var, bg=BridgeTheme.BG, fg=BridgeTheme.MUTED).pack(anchor=tk.W, pady=(6, 0))

        input_card, input_body = create_card(self.root, "文本输入")
        input_card.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 12))
        self.input_text = scrolledtext.ScrolledText(input_body, font=("Microsoft YaHei UI", 11), height=10, wrap=tk.WORD, relief=tk.FLAT)
        self.input_text.pack(fill=tk.BOTH, expand=True)

        tk.Button(self.root, text="合成语音", command=self._run_tts, bg=BridgeTheme.PRIMARY, fg="white", relief=tk.FLAT, padx=16, pady=10).pack(anchor=tk.W, padx=16)

        result_card, result_body = create_card(self.root, "输出")
        result_card.pack(fill=tk.BOTH, expand=True, padx=16, pady=16)
        self.output_text = scrolledtext.ScrolledText(result_body, font=("Consolas", 11), wrap=tk.WORD, relief=tk.FLAT)
        self.output_text.pack(fill=tk.BOTH, expand=True)

    def _run_tts(self) -> None:
        text = self.input_text.get("1.0", tk.END).strip()
        try:
            result = self.service.synthesize(text)
        except Exception as exc:
            messagebox.showerror("TTS 失败", str(exc))
            return
        lines = [f"输出文件: {result.audio_path}", f"引擎: {result.engine}", "", "日志:"]
        lines.extend(f"- {note}" for note in result.notes)
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, "\n".join(lines))
        self.status_var.set(f"语音合成完成: {os.path.basename(result.audio_path)}")


if __name__ == "__main__":
    root = tk.Tk()
    TTSApp(root)
    root.mainloop()
