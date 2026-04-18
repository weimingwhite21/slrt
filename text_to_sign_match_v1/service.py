from __future__ import annotations

import gzip
import pickle
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common_v1.bridge_paths import CSL_DAILY_DIR, CSL_DAILY_FRAMES_DIR


@dataclass
class MatchResult:
    sample_name: str
    text: str
    gloss: str
    score: float
    frame_dir: str
    split: str


class SignMatchService:
    def __init__(self) -> None:
        self._to_simplified = self._build_simplifier()
        self._samples = self._load_samples()

    @staticmethod
    def _builtin_t2s(text: str) -> str:
        # ASCII-safe fallback map for frequent Traditional Chinese characters.
        mapping = {
            "\u5011": "\u4eec",  # 們->们
            "\u59b3": "\u4f60",  # 妳->你
            "\u9019": "\u8fd9",  # 這->这
            "\u500b": "\u4e2a",  # 個->个
            "\u70ba": "\u4e3a",  # 為->为
            "\u8207": "\u4e0e",  # 與->与
            "\u8aaa": "\u8bf4",  # 說->说
            "\u807d": "\u542c",  # 聽->听
            "\u8acb": "\u8bf7",  # 請->请
            "\u8b1d": "\u8c22",  # 謝->谢
            "\u958b": "\u5f00",  # 開->开
            "\u95dc": "\u5173",  # 關->关
            "\u5c0d": "\u5bf9",  # 對->对
            "\u932f": "\u9519",  # 錯->错
            "\u5f8c": "\u540e",  # 後->后
            "\u4f86": "\u6765",  # 來->来
            "\u9084": "\u8fd8",  # 還->还
            "\u55ce": "\u5417",  # 嗎->吗
            "\u9ebc": "\u4e48",  # 麼->么
            "\u88e1": "\u91cc",  # 裡->里
            "\u88cf": "\u91cc",  # 裏->里
            "\u65bc": "\u4e8e",  # 於->于
            "\u7d66": "\u7ed9",  # 給->给
            "\u8cb7": "\u4e70",  # 買->买
            "\u8ce3": "\u5356",  # 賣->卖
            "\u865f": "\u53f7",  # 號->号
            "\u8eca": "\u8f66",  # 車->车
            "\u96fb": "\u7535",  # 電->电
            "\u982d": "\u5934",  # 頭->头
            "\u9ad4": "\u4f53",  # 體->体
            "\u6c23": "\u6c14",  # 氣->气
            "\u6b61": "\u6b22",  # 歡->欢
            "\u6a02": "\u4e50",  # 樂->乐
            "\u898b": "\u89c1",  # 見->见
            "\u8a9e": "\u8bed",  # 語->语
            "\u8b58": "\u8bc6",  # 識->识
            "\u8b6f": "\u8bd1",  # 譯->译
            "\u6b77": "\u5386",  # 歷->历
        }
        return "".join(mapping.get(ch, ch) for ch in (text or ""))

    def _build_simplifier(self) -> Callable[[str], str]:
        try:
            from opencc import OpenCC  # type: ignore

            cc = OpenCC("t2s")
            return lambda s: cc.convert(s)
        except Exception:
            pass

        try:
            from hanziconv import HanziConv  # type: ignore

            return lambda s: HanziConv.toSimplified(s)
        except Exception:
            pass

        return self._builtin_t2s

    def _to_simplified_text(self, text: str) -> str:
        return self._to_simplified((text or "").strip())

    @staticmethod
    def _normalize_text(text: str) -> str:
        s = (text or "").strip().lower()
        s = re.sub(r"[^\w\u4e00-\u9fff]+", "", s)
        return s.replace("_", "")

    @staticmethod
    def _split_candidates(query: str) -> List[str]:
        raw = (query or "").strip()
        if not raw:
            return []
        parts = re.split(r"[\u3002\uff0c\uff01\uff1f\uff1b\u3001,\.!?;\n\r]+", raw)
        candidates: List[str] = []
        for part in [raw] + parts:
            p = part.strip()
            if p and p not in candidates:
                candidates.append(p)
        candidates.sort(key=len, reverse=True)
        return candidates

    def _load_split(self, split: str) -> List[dict]:
        file_path = CSL_DAILY_DIR / f"csl-daily.{split}"
        with gzip.open(file_path, "rb") as handle:
            data = pickle.load(handle)
        for sample in data:
            sample["split"] = split
        return data

    def _load_samples(self) -> List[dict]:
        samples: List[dict] = []
        for split in ("train", "dev", "test"):
            samples.extend(self._load_split(split))
        return samples

    def search(self, query: str, top_k: int = 5) -> List[MatchResult]:
        query_simplified = self._to_simplified_text(query)
        candidates = self._split_candidates(query_simplified)
        if not candidates:
            return []

        primary = candidates[0]
        primary_norm = self._normalize_text(primary)

        scored: List[MatchResult] = []
        for sample in self._samples:
            text_raw = str(sample.get("text", "")).strip()
            gloss_raw = str(sample.get("gloss", "")).strip()
            text = self._to_simplified_text(text_raw)
            gloss = self._to_simplified_text(gloss_raw)

            text_norm = self._normalize_text(text)
            gloss_norm = self._normalize_text(gloss)

            best_score = 0.0
            for c in candidates:
                c_norm = self._normalize_text(c)
                if not c_norm:
                    continue

                score_raw = max(
                    SequenceMatcher(None, c, text).ratio(),
                    SequenceMatcher(None, c, gloss).ratio(),
                )
                score_norm = max(
                    SequenceMatcher(None, c_norm, text_norm).ratio(),
                    SequenceMatcher(None, c_norm, gloss_norm).ratio(),
                )

                score = max(score_raw * 0.55, score_norm * 0.85)
                if c in text or c in gloss:
                    score += 0.22
                if c_norm in text_norm or c_norm in gloss_norm:
                    score += 0.33
                if c == primary:
                    score += 0.03
                best_score = max(best_score, score)

            if primary_norm and (primary_norm in text_norm or primary_norm in gloss_norm):
                best_score += 0.08

            scored.append(
                MatchResult(
                    sample_name=sample["name"],
                    text=text,
                    gloss=gloss,
                    score=best_score,
                    frame_dir=str(CSL_DAILY_FRAMES_DIR / sample["name"]),
                    split=sample["split"],
                )
            )

        return sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]
