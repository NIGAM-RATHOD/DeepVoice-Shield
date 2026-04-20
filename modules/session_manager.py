"""
session_manager.py — Session Tracking, Reporting & Persistence
DeepVoice Shield | Professional AI Voice Deepfake Detector

Manages:
  - Per-session event log with timestamps
  - Rolling confidence history (ring buffer for charts)
  - Session summary statistics
  - JSON report export
  - Threat timeline tracking
"""

import json
import os
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from collections import deque
from datetime import datetime

# ─── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class AnalysisEvent:
    timestamp:    float
    confidence:   float           # acoustic human confidence (0–100)
    threat_level: str = "CLEAR"   # from Claude
    transcript:   str = ""
    flags_count:  int = 0
    breakdown:    Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class SessionStats:
    session_id:         str
    start_time:         float
    end_time:           Optional[float] = None
    mode:               str = "realtime"
    source:             str = "microphone"
    total_chunks:       int = 0
    avg_confidence:     float = 0.0
    min_confidence:     float = 100.0
    max_confidence:     float = 0.0
    total_flags:        int = 0
    highest_threat:     str = "CLEAR"
    alert_count:        int = 0
    transcript_chars:   int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


# ─── Session Manager ──────────────────────────────────────────────────────────

THREAT_ORDER = ["CLEAR", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

HISTORY_SIZE = 120   # samples stored for chart (120 × 3s = 6 min rolling window)


class SessionManager:
    """
    Central state tracker for a single analysis session.

    Thread-safe via an internal lock.
    """

    LOG_DIR = "logs"

    def __init__(self, mode: str = "realtime", source: str = "microphone"):
        self._lock = threading.Lock()

        ts = time.time()
        self.session_id = datetime.fromtimestamp(ts).strftime("session_%Y%m%d_%H%M%S")

        self.stats = SessionStats(
            session_id=self.session_id,
            start_time=ts,
            mode=mode,
            source=source,
        )

        self._events:      List[AnalysisEvent] = []
        self._confidence_history: deque = deque(maxlen=HISTORY_SIZE)
        self._timestamps:         deque = deque(maxlen=HISTORY_SIZE)
        self._threat_history:     deque = deque(maxlen=HISTORY_SIZE)
        self._transcript_buffer:  str   = ""
        self._claude_reports:     List[Dict] = []

        os.makedirs(self.LOG_DIR, exist_ok=True)

    # ── Public API ──────────────────────────────────────────────────────────

    def record_chunk(
        self,
        confidence: float,
        transcript: str = "",
        threat_level: str = "CLEAR",
        flags_count: int = 0,
        breakdown: Optional[Dict] = None,
    ) -> None:
        """Record one analysis chunk result."""
        event = AnalysisEvent(
            timestamp=time.time(),
            confidence=confidence,
            threat_level=threat_level,
            transcript=transcript,
            flags_count=flags_count,
            breakdown=breakdown or {},
        )
        with self._lock:
            self._events.append(event)
            self._confidence_history.append(confidence)
            self._timestamps.append(event.timestamp)
            self._threat_history.append(threat_level)

            # Update rolling stats
            s = self.stats
            s.total_chunks += 1
            conf_vals = list(self._confidence_history)
            s.avg_confidence = float(sum(conf_vals) / len(conf_vals))
            s.min_confidence = min(s.min_confidence, confidence)
            s.max_confidence = max(s.max_confidence, confidence)
            s.total_flags += flags_count
            s.transcript_chars += len(transcript)

            # Track highest threat level seen
            if THREAT_ORDER.index(threat_level) > THREAT_ORDER.index(s.highest_threat):
                s.highest_threat = threat_level

            if confidence < 60.0:
                s.alert_count += 1

            if transcript:
                self._transcript_buffer += " " + transcript

    def record_claude_report(self, report_dict: Dict) -> None:
        with self._lock:
            self._claude_reports.append({
                "timestamp": time.time(),
                "report": report_dict,
            })

    def get_confidence_series(self) -> List[float]:
        with self._lock:
            return list(self._confidence_history)

    def get_timestamp_series(self) -> List[float]:
        with self._lock:
            return list(self._timestamps)

    def get_full_transcript(self) -> str:
        with self._lock:
            return self._transcript_buffer.strip()

    def get_stats(self) -> Dict:
        with self._lock:
            return self.stats.to_dict()

    def get_recent_events(self, n: int = 20) -> List[Dict]:
        with self._lock:
            return [e.to_dict() for e in self._events[-n:]]

    def get_threat_distribution(self) -> Dict[str, int]:
        """Count of each threat level across all recorded chunks."""
        with self._lock:
            dist: Dict[str, int] = {t: 0 for t in THREAT_ORDER}
            for e in self._events:
                dist[e.threat_level] = dist.get(e.threat_level, 0) + 1
            return dist

    def get_elapsed(self) -> float:
        return time.time() - self.stats.start_time

    # ── Report Export ────────────────────────────────────────────────────────

    def save_report(self, extra: Optional[Dict] = None) -> str:
        """Persist full session as JSON report and return filepath."""
        with self._lock:
            self.stats.end_time = time.time()
            report = {
                "meta": {
                    "tool": "DeepVoice Shield v2.0",
                    "session_id": self.session_id,
                    "generated_at": datetime.now().isoformat(),
                },
                "stats": self.stats.to_dict(),
                "threat_distribution": self.get_threat_distribution(),
                "confidence_series": list(self._confidence_history),
                "full_transcript": self._transcript_buffer.strip(),
                "claude_reports": self._claude_reports,
                "events": [e.to_dict() for e in self._events],
            }
            if extra:
                report["extra"] = extra

        path = os.path.join(self.LOG_DIR, f"{self.session_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

        print(f"[Session] ✓ Report saved → {path}")
        return path

    def get_dashboard_state(self) -> Dict[str, Any]:
        """Compact state dict for web dashboard polling."""
        with self._lock:
            last_event = self._events[-1] if self._events else None
            latest_claude = self._claude_reports[-1]["report"] if self._claude_reports else {}

        return {
            "session_id":   self.session_id,
            "elapsed":      self.get_elapsed(),
            "confidence":   last_event.confidence if last_event else 100.0,
            "threat_level": last_event.threat_level if last_event else "CLEAR",
            "avg_confidence": self.stats.avg_confidence,
            "min_confidence": self.stats.min_confidence,
            "total_chunks": self.stats.total_chunks,
            "alert_count":  self.stats.alert_count,
            "total_flags":  self.stats.total_flags,
            "highest_threat": self.stats.highest_threat,
            "transcript_preview": self._transcript_buffer[-500:].strip(),
            "confidence_series": list(self._confidence_history),
            "threat_history":    list(self._threat_history),
            "claude": latest_claude,
        }
