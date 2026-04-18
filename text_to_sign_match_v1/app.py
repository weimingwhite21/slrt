from __future__ import annotations

import tkinter as tk
from pathlib import Path
import sys
from tkinter import scrolledtext

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
from PIL import Image, ImageTk

from common_v1.ui_helpers import BridgeTheme, create_card
from text_to_sign_match_v1.service import MatchResult, SignMatchService


class SignMatchApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Text to Sign Match v1")
        self.root.geometry("1280x780")
        self.root.configure(bg=BridgeTheme.BG)
        self.service = SignMatchService()
        self.preview_photo = None
        self.status_var = tk.StringVar(value="输入一句中文文本，从 CSL-Daily 中检索最相近的手语样本。")
        self._matches: list[MatchResult] = []
        self._build()

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=BridgeTheme.BG)
        header.pack(fill=tk.X, padx=16, pady=16)
        tk.Label(header, text="文字转手语样本匹配", bg=BridgeTheme.BG, fg=BridgeTheme.TEXT, font=("Microsoft YaHei UI", 22, "bold")).pack(anchor=tk.W)
        tk.Label(header, textvariable=self.status_var, bg=BridgeTheme.BG, fg=BridgeTheme.MUTED).pack(anchor=tk.W, pady=(6, 0))

        search_bar = tk.Frame(self.root, bg=BridgeTheme.BG)
        search_bar.pack(fill=tk.X, padx=16)
        self.query_var = tk.StringVar()
        tk.Entry(search_bar, textvariable=self.query_var, font=("Microsoft YaHei UI", 12), width=48).pack(side=tk.LEFT, padx=(0, 10))
        tk.Button(search_bar, text="检索样本", command=self._search, bg=BridgeTheme.PRIMARY, fg="white", relief=tk.FLAT, padx=16, pady=10).pack(side=tk.LEFT)

        content = tk.Frame(self.root, bg=BridgeTheme.BG)
        content.pack(fill=tk.BOTH, expand=True, padx=16, pady=16)
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=1)
        content.grid_rowconfigure(0, weight=1)

        list_card, list_body = create_card(content, "候选样本")
        list_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.result_box = scrolledtext.ScrolledText(list_body, font=("Consolas", 11), wrap=tk.WORD, relief=tk.FLAT)
        self.result_box.pack(fill=tk.BOTH, expand=True)

        preview_card, preview_body = create_card(content, "样本预览")
        preview_card.grid(row=0, column=1, sticky="nsew")
        self.preview_label = tk.Label(preview_body, bg=BridgeTheme.PANEL)
        self.preview_label.pack(fill=tk.BOTH, expand=True)

    def _search(self) -> None:
        query = self.query_var.get().strip()
        self._matches = self.service.search(query)
        self.result_box.delete("1.0", tk.END)
        if not self._matches:
            self.result_box.insert(tk.END, "未找到匹配样本。")
            return
        lines = []
        for idx, match in enumerate(self._matches, start=1):
            lines.append(f"{idx}. {match.text}")
            lines.append(f"   gloss: {match.gloss}")
            lines.append(f"   sample: {match.sample_name} ({match.split}) score={match.score:.3f}")
        self.result_box.insert(tk.END, "\n".join(lines))
        self._show_preview(self._matches[0])
        self.status_var.set(f"已找到 {len(self._matches)} 个候选样本，当前显示最佳匹配。")

    def _show_preview(self, match: MatchResult) -> None:
        frame_dir = Path(match.frame_dir)
        frame_paths = sorted(frame_dir.glob("*.jpg"))[:4]
        if not frame_paths:
            self.preview_label.configure(text="未找到样本帧", image="", fg=BridgeTheme.MUTED)
            return
        frames = [cv2.imread(str(path)) for path in frame_paths]
        frames = [cv2.resize(frame, (240, 240)) for frame in frames if frame is not None]
        while len(frames) < 4:
            frames.append(frames[-1].copy())
        grid = cv2.vconcat([cv2.hconcat(frames[:2]), cv2.hconcat(frames[2:4])])
        image = Image.fromarray(grid[:, :, ::-1])
        photo = ImageTk.PhotoImage(image)
        self.preview_photo = photo
        self.preview_label.configure(image=photo)


if __name__ == "__main__":
    root = tk.Tk()
    SignMatchApp(root)
    root.mainloop()
