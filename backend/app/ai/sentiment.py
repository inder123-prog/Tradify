import logging
from dataclasses import dataclass

from app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SentimentResult:
    label: str
    score: float


class FinbertSentimentAnalyzer:
    """Lazy FinBERT wrapper with a deterministic finance-lexicon fallback."""

    bullish_terms = {
        "beat",
        "beats",
        "raise",
        "raised",
        "upgrade",
        "rally",
        "surge",
        "growth",
        "record",
        "profit",
        "bullish",
        "outperform",
        "demand",
    }
    bearish_terms = {
        "miss",
        "cut",
        "downgrade",
        "slump",
        "drop",
        "lawsuit",
        "probe",
        "risk",
        "weak",
        "loss",
        "bearish",
        "underperform",
        "delay",
    }

    def __init__(self, settings: Settings):
        self.settings = settings
        self._pipeline = None
        self._load_failed = False

    def analyze(self, text: str) -> SentimentResult:
        if not self.settings.mock_mode:
            result = self._try_finbert(text)
            if result:
                return result
        return self._fallback(text)

    def _try_finbert(self, text: str) -> SentimentResult | None:
        if self._load_failed:
            return None
        try:
            if self._pipeline is None:
                from transformers import pipeline

                self._pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")
            raw = self._pipeline(text[:2000])[0]
            label = str(raw["label"]).lower()
            confidence = float(raw["score"])
            mapped = {"positive": "bullish", "negative": "bearish", "neutral": "neutral"}.get(label, "neutral")
            signed = confidence if mapped == "bullish" else -confidence if mapped == "bearish" else 0.0
            return SentimentResult(label=mapped, score=round(signed, 4))
        except Exception as exc:  # pragma: no cover - depends on optional model availability
            logger.warning("FinBERT unavailable, using fallback sentiment: %s", exc)
            self._load_failed = True
            return None

    def _fallback(self, text: str) -> SentimentResult:
        tokens = {token.strip(".,:;!?()[]{}\"'").lower() for token in text.split()}
        pos = len(tokens & self.bullish_terms)
        neg = len(tokens & self.bearish_terms)
        if pos == neg:
            return SentimentResult(label="neutral", score=0.0)
        score = (pos - neg) / max(pos + neg, 1)
        label = "bullish" if score > 0 else "bearish"
        return SentimentResult(label=label, score=round(max(min(score, 1.0), -1.0), 4))
