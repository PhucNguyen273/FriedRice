from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from .config import Settings

logger = logging.getLogger("retrieval.query")

_VI_CHAR_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WeightedQuery:
    text: str
    weight: float


class QueryPipeline:
    """Detects VI/EN, translates VI->EN offline, and builds general multi-view queries."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._tokenizer = None
        self._model = None
        enable_trans = getattr(
            settings,
            "enable_translation",
            getattr(settings, "enable_vi_translation", True),
        )
        if enable_trans:
            self._load_translator()

    def _load_translator(self) -> None:
        try:
            from transformers import MarianMTModel, MarianTokenizer

            model_name = getattr(
                self.settings,
                "translation_model",
                getattr(self.settings, "vi_en_model_name", "Helsinki-NLP/opus-mt-vi-en"),
            )
            self._tokenizer = MarianTokenizer.from_pretrained(model_name)
            self._model = MarianMTModel.from_pretrained(model_name)
            self._model.eval()
            logger.info("VI->EN translation model loaded (%s).", model_name)
        except Exception as exc:  # noqa: BLE001
            self._tokenizer = None
            self._model = None
            logger.warning("Could not load VI->EN translator (%s); using raw query.", exc)

    @staticmethod
    def is_vietnamese(text: str) -> bool:
        return bool(_VI_CHAR_RE.search(text))

    def translate_vi_to_en(self, text: str) -> str:
        if self._model is None or self._tokenizer is None:
            return text
        inputs = self._tokenizer([text], return_tensors="pt", padding=True, truncation=True)
        translated = self._model.generate(**inputs, max_new_tokens=64)
        out = self._tokenizer.decode(translated[0], skip_special_tokens=True).strip()
        return out or text

    @staticmethod
    def _expand_english(en_query: str) -> list[str]:
        clean = en_query.strip().rstrip(".")
        lower = clean.lower()
        candidates = [
            f"Indoor room camera photo of {lower}",
            f"A scene showing {lower}",
        ]
        seen = {lower, en_query.lower()}
        out: list[str] = []
        for c in candidates:
            if c.lower() not in seen:
                seen.add(c.lower())
                out.append(c)
        return out

    def prepare_queries(self, raw_query: str) -> tuple[list[WeightedQuery], str | None]:
        q = raw_query.strip()
        if not q:
            return [], None

        if self.is_vietnamese(q):
            en_query = self.translate_vi_to_en(q)
            queries = [
                WeightedQuery(text=en_query, weight=1.0),
                WeightedQuery(text=q, weight=0.15),
            ]
            for exp in self._expand_english(en_query):
                queries.append(WeightedQuery(text=exp, weight=0.4))
            return queries, en_query

        queries = [WeightedQuery(text=q, weight=1.0)]
        for exp in self._expand_english(q):
            queries.append(WeightedQuery(text=exp, weight=0.4))
        return queries, q