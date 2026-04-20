"""
threat_scorer.py — Combined Acoustic + Semantic Threat Engine
DeepVoice Shield | Professional AI Voice Deepfake Detector

Fuses:
  - Acoustic ML confidence (from Random Forest / GBT ensemble)
  - Claude semantic threat score
into a single weighted ThreatScore with severity level, color coding,
and actionable recommendations.
"""

from dataclasses import dataclass
from typing import Optional, List, Dict
import time

# ─── Threat Levels ────────────────────────────────────────────────────────────

THREAT_COLORS = {
    "CLEAR":    "#22c55e",   # green
    "LOW":      "#84cc16",   # lime
    "MEDIUM":   "#f59e0b",   # amber
    "HIGH":     "#ef4444",   # red
    "CRITICAL": "#7c3aed",   # purple
}

THREAT_ICONS = {
    "CLEAR":    "✅",
    "LOW":      "🟡",
    "MEDIUM":   "⚠️",
    "HIGH":     "🔴",
    "CRITICAL": "🚨",
}

THREAT_RECOMMENDATIONS = {
    "CLEAR":    "No immediate concern. Continue monitoring.",
    "LOW":      "Slightly suspicious patterns detected. Remain cautious.",
    "MEDIUM":   "Possible AI voice or social engineering. Do NOT share any personal information.",
    "HIGH":     "Strong indicators of AI deepfake. End the call and verify via official channels.",
    "CRITICAL": "CRITICAL: High-confidence AI deepfake with active social engineering. HANG UP IMMEDIATELY.",
}

THREAT_LEVEL_ORDER = ["CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


@dataclass
class ThreatScore:
    acoustic_confidence:  float   # 0–100 (human confidence from ML)
    semantic_threat_score: float  # 0–100 (from Claude)
    combined_score:       float   # 0–100 (final fused score)
    threat_level:         str     # CLEAR / LOW / MEDIUM / HIGH / CRITICAL
    color:                str     # hex color
    icon:                 str     # emoji icon
    recommendation:       str
    red_flags:            List[str]
    timestamp:            float
    breakdown:            Dict


def _combined(acoustic: float, semantic: float) -> float:
    """
    Fuse acoustic and semantic signals.
    
    acoustic_risk = 100 - acoustic_confidence   (0=very human, 100=very AI)
    semantic_risk = semantic_threat_score        (0=clear, 100=critical)
    
    Weighting: acoustic 55%, semantic 45%
    """
    acoustic_risk = 100.0 - acoustic
    return 0.55 * acoustic_risk + 0.45 * semantic


def _risk_to_level(combined: float) -> str:
    if combined < 15:
        return "CLEAR"
    elif combined < 35:
        return "LOW"
    elif combined < 55:
        return "MEDIUM"
    elif combined < 75:
        return "HIGH"
    else:
        return "CRITICAL"


class ThreatScorer:
    """
    Combines acoustic + semantic signals into a final ThreatScore.
    Provides smoothing via exponential moving average.
    """

    SMOOTHING = 0.3   # EMA alpha

    def __init__(self):
        self._ema_acoustic  = 100.0   # Start assuming human
        self._ema_semantic  = 0.0
        self._last_score: Optional[ThreatScore] = None

    def score(
        self,
        acoustic_confidence: float,
        semantic_threat_score: float = 0.0,
        red_flags: Optional[List[str]] = None,
        breakdown: Optional[Dict] = None,
    ) -> ThreatScore:
        """
        Compute a fused ThreatScore.

        Args:
            acoustic_confidence:  ML ensemble human confidence (0–100)
            semantic_threat_score: Claude threat score (0–100; default 0 = no analysis yet)
            red_flags:            List of semantic red flag strings
            breakdown:            Per-model confidence breakdown dict

        Returns:
            ThreatScore with full context
        """
        red_flags   = red_flags or []
        breakdown   = breakdown or {}

        # Smooth signals with EMA
        self._ema_acoustic  = (1 - self.SMOOTHING) * self._ema_acoustic  + self.SMOOTHING * acoustic_confidence
        self._ema_semantic  = (1 - self.SMOOTHING) * self._ema_semantic   + self.SMOOTHING * semantic_threat_score

        # Fuse
        combined = _combined(self._ema_acoustic, self._ema_semantic)
        combined = max(0.0, min(100.0, combined))

        level = _risk_to_level(combined)

        # Bump level if critical red flags present
        if len(red_flags) >= 3 and THREAT_LEVEL_ORDER.index(level) < THREAT_LEVEL_ORDER.index("HIGH"):
            level = "HIGH"
        if len(red_flags) >= 5:
            level = "CRITICAL"

        ts = ThreatScore(
            acoustic_confidence  = round(self._ema_acoustic, 2),
            semantic_threat_score= round(self._ema_semantic, 2),
            combined_score       = round(combined, 2),
            threat_level         = level,
            color                = THREAT_COLORS[level],
            icon                 = THREAT_ICONS[level],
            recommendation       = THREAT_RECOMMENDATIONS[level],
            red_flags            = red_flags,
            timestamp            = time.time(),
            breakdown            = breakdown,
        )
        self._last_score = ts
        return ts

    def get_last(self) -> Optional[ThreatScore]:
        return self._last_score

    def reset(self) -> None:
        self._ema_acoustic = 100.0
        self._ema_semantic = 0.0
        self._last_score   = None
