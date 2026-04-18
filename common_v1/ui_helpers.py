from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Optional

from PIL import Image, ImageTk


class BridgeTheme:
    BG = "#f4efe6"
    CARD = "#fffdf9"
    PRIMARY = "#155e57"
    PRIMARY_SOFT = "#d9ece8"
    SECONDARY = "#f2e3cf"
    TEXT = "#1f2d2b"
    MUTED = "#60716d"
    BORDER = "#d9d3c8"
    PANEL = "#f8f4ec"
    SHADOW = "#ece5d9"


def load_tk_image(image_path: Path, size: tuple[int, int]) -> Optional[ImageTk.PhotoImage]:
    if not image_path.exists():
        return None
    image = Image.open(image_path).convert("RGBA")
    image = image.resize(size, Image.LANCZOS)
    return ImageTk.PhotoImage(image)


def create_card(parent: tk.Widget, title: str, *, subtitle: str = "") -> tuple[tk.Frame, tk.Frame]:
    card = tk.Frame(parent, bg=BridgeTheme.CARD, highlightbackground=BridgeTheme.BORDER, highlightthickness=1)
    header = tk.Frame(card, bg=BridgeTheme.CARD)
    header.pack(fill=tk.X, padx=12, pady=(10, 6))
    tk.Label(
        header,
        text=title,
        bg=BridgeTheme.CARD,
        fg=BridgeTheme.TEXT,
        font=("Microsoft YaHei UI", 13, "bold"),
    ).pack(anchor=tk.W)
    if subtitle:
        tk.Label(
            header,
            text=subtitle,
            bg=BridgeTheme.CARD,
            fg=BridgeTheme.MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor=tk.W, pady=(4, 0))
    tk.Frame(card, bg=BridgeTheme.PRIMARY_SOFT, height=2).pack(fill=tk.X, padx=12)
    body = tk.Frame(card, bg=BridgeTheme.CARD)
    body.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    return card, body


class ToolTip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.tip_window: Optional[tk.Toplevel] = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _show(self, _event=None) -> None:
        if self.tip_window or not self.text:
            return
        x = self.widget.winfo_rootx() + 18
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            tw,
            text=self.text,
            justify=tk.LEFT,
            bg="#1f2d2b",
            fg="#fffdf9",
            relief=tk.SOLID,
            borderwidth=1,
            font=("Microsoft YaHei UI", 9),
            padx=10,
            pady=6,
        )
        label.pack()

    def _hide(self, _event=None) -> None:
        if self.tip_window is not None:
            self.tip_window.destroy()
            self.tip_window = None


def add_tooltip(widget: tk.Widget, text: str) -> None:
    ToolTip(widget, text)
