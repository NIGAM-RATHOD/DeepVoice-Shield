"""
claude_analysis.py — Advanced Semantic Threat Analyzer (Claude)
DeepVoice Shield | Professional AI Voice Deepfake Detector

Sends transcript windows to Claude for:
  - AI TTS phrasing pattern detection
  - Social engineering / vishing tactic identification
  - Urgency manipulation scoring
  - Named entity extraction (requesting sensitive data)
  - MITRE ATT&CK for Enterprise social engineering mapping

Returns structured ThreatReport with threat level CRITICAL / HIGH / MEDIUM / LOW / CLEAR.
"""

import os
import json
import time
import threading
import re
from typing import Optional, Dict, List
from dataclasses import dataclass, field, asdict
from anthropic import Anthropic, APIConnectionError, RateLimitError, APIStatusError

# ─── Threat Model ─────────────────────────────────────────────────────────────

@dataclass
class ThreatReport:
    speech_naturalness_score: int = 100       # 0–100; lower = more suspicious
    overall_threat_level: str = "CLEAR"        # CLEAR / LOW / MEDIUM / HIGH / CRITICAL
    threat_score: int = 0                       # 0–100 composite threat
    red_flags: List[str] = field(default_factory=list)
    social_engineering_tactics: List[str] = field(default_factory=list)
    urgency_indicators: List[str] = field(default_factory=list)
    sensitive_data_requests: List[str] = field(default_factory=list)
    suspicious_phrases: List[str] = field(default_factory=list)
    mitre_techniques: List[str] = field(default_factory=list)
    summary: str = ""
    analyzed_at: float = field(default_factory=time.time)
    transcript_length: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


# ─── Threat Level Mapping ─────────────────────────────────────────────────────

THREAT_LEVEL_MAP = {
    (0, 20):   "CLEAR",
    (20, 40):  "LOW",
    (40, 60):  "MEDIUM",
    (60, 80):  "HIGH",
    (80, 101): "CRITICAL",
}

def _score_to_level(score: int) -> str:
    for (lo, hi), level in THREAT_LEVEL_MAP.items():
        if lo <= score < hi:
            return level
    return "CLEAR"


# ─── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a specialized cybersecurity AI trained in vishing (voice phishing) \
and AI deepfake voice detection. You analyze call transcripts and identify social engineering \
attacks, scripted AI TTS patterns, and fraud tactics. You output ONLY valid, parseable JSON. \
Never add markdown, never add commentary outside the JSON."""

USER_PROMPT_TEMPLATE = """Analyze the following voice call transcript for potential AI deepfake \
vishing threats. The call may be from a legitimate human or an AI-generated scam call.

=== TRANSCRIPT ===
{transcript}
=================

Evaluate along these dimensions:
1. **Speech Naturalness** (0–100): Does the speech sound scripted, robotic, or perfectly structured? \
   Real humans make errors, pause, self-correct. AI TTS is often unnaturally smooth.
2. **Social Engineering Tactics**: Identify authority impersonation, pretexting, fear induction, \
   reciprocity exploitation, scarcity/urgency creation.
3. **Urgency Manipulation**: Phrases like "act now", "account will be locked", "immediate action required".
4. **Sensitive Data Requests**: Requests for SSN, passwords, OTPs, bank account numbers, card details.
5. **Suspicious Phrases**: Phrases typical of scripted scam calls.
6. **MITRE ATT&CK Techniques**: Map any identified tactics to MITRE ATT&CK for Enterprise \
   Social Engineering sub-techniques (e.g., T1598, T1566).

Respond ONLY with this exact JSON structure (no markdown, no extra text):
{{
    "speech_naturalness_score": <int 0-100>,
    "threat_score": <int 0-100>,
    "overall_threat_level": "<CLEAR|LOW|MEDIUM|HIGH|CRITICAL>",
    "red_flags": [<list of specific concerning elements found>],
    "social_engineering_tactics": [<list of identified SE tactics>],
    "urgency_indicators": [<list of urgency phrases found verbatim>],
    "sensitive_data_requests": [<list of data types being requested>],
    "suspicious_phrases": [<list of suspicious quoted phrases from transcript>],
    "mitre_techniques": [<list of MITRE technique IDs with names>],
    "summary": "<2-3 sentence threat assessment>"
}}"""


# ─── Analyzer Class ───────────────────────────────────────────────────────────

class ClaudeAnalyzer:
    """
    Manages Claude API calls for vishing transcript analysis.

    Features:
      - Exponential backoff retry on rate limits
      - Response JSON extraction + validation
      - Fallback heuristic analysis (no API key required)
      - Thread-safe result storage
      - Analysis history caching
    """

    MAX_RETRIES     = 3
    BACKOFF_BASE    = 2.0       # seconds
    MAX_TRANSCRIPT  = 3000      # chars sent to Claude (last N chars of accumulated)
    MODEL           = "claude-opus-4-5"

    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        self.client: Optional[Anthropic] = None
        self.last_report: Optional[ThreatReport] = None
        self._lock = threading.Lock()
        self._history: List[ThreatReport] = []

        if self.api_key:
            try:
                self.client = Anthropic(api_key=self.api_key)
                print("[ClaudeAnalyzer] ✓ Anthropic client initialized.")
            except Exception as e:
                print(f"[ClaudeAnalyzer] ✗ Failed to init Anthropic client: {e}")
        else:
            print("[ClaudeAnalyzer] ⚠ No ANTHROPIC_API_KEY found. Using heuristic fallback.")

    def analyze_transcript(self, transcript: str) -> Optional[ThreatReport]:
        """
        Analyze the transcript. Returns a ThreatReport.
        Falls back to heuristic analysis if no API key.
        """
        if not transcript or not transcript.strip():
            return None

        # Trim to last MAX_TRANSCRIPT chars to stay within token budget
        trimmed = transcript[-self.MAX_TRANSCRIPT:]

        if self.client:
            report = self._analyze_with_claude(trimmed)
        else:
            report = self._heuristic_analysis(trimmed)

        if report:
            report.transcript_length = len(transcript)
            with self._lock:
                self.last_report = report
                self._history.append(report)
                # Keep last 20 reports
                if len(self._history) > 20:
                    self._history.pop(0)

        return report

    def _analyze_with_claude(self, transcript: str) -> Optional[ThreatReport]:
        """Send transcript to Claude with retry logic."""
        prompt = USER_PROMPT_TEMPLATE.format(transcript=transcript)
        last_error = None

        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.messages.create(
                    model=self.MODEL,
                    max_tokens=600,
                    temperature=0.1,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw_text = response.content[0].text.strip()
                return self._parse_response(raw_text)

            except RateLimitError as e:
                wait = self.BACKOFF_BASE ** (attempt + 1)
                print(f"[ClaudeAnalyzer] Rate limit hit. Retrying in {wait:.0f}s (attempt {attempt+1}/{self.MAX_RETRIES})")
                time.sleep(wait)
                last_error = e

            except APIConnectionError as e:
                wait = self.BACKOFF_BASE ** (attempt + 1)
                print(f"[ClaudeAnalyzer] Connection error. Retrying in {wait:.0f}s...")
                time.sleep(wait)
                last_error = e

            except APIStatusError as e:
                print(f"[ClaudeAnalyzer] API error {e.status_code}: {e.message}")
                return self._heuristic_analysis(transcript)

            except Exception as e:
                print(f"[ClaudeAnalyzer] Unexpected error: {e}")
                last_error = e
                break

        print(f"[ClaudeAnalyzer] All retries failed: {last_error}")
        return self._heuristic_analysis(transcript)

    def _parse_response(self, raw: str) -> Optional[ThreatReport]:
        """Extract and validate JSON from Claude's response."""
        try:
            # Strip markdown code fences if present
            json_str = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`")
            data = json.loads(json_str)

            report = ThreatReport(
                speech_naturalness_score=int(data.get("speech_naturalness_score", 80)),
                threat_score=int(data.get("threat_score", 0)),
                overall_threat_level=data.get("overall_threat_level", "CLEAR"),
                red_flags=data.get("red_flags", []),
                social_engineering_tactics=data.get("social_engineering_tactics", []),
                urgency_indicators=data.get("urgency_indicators", []),
                sensitive_data_requests=data.get("sensitive_data_requests", []),
                suspicious_phrases=data.get("suspicious_phrases", []),
                mitre_techniques=data.get("mitre_techniques", []),
                summary=data.get("summary", ""),
            )
            return report

        except json.JSONDecodeError as e:
            print(f"[ClaudeAnalyzer] JSON parse error: {e}\nRaw: {raw[:200]}")
            return None
        except Exception as e:
            print(f"[ClaudeAnalyzer] Parse error: {e}")
            return None

    def _heuristic_analysis(self, transcript: str) -> ThreatReport:
        """
        Rule-based heuristic analysis when Claude API is unavailable.
        Provides basic pattern matching for common vishing scripts.
        """
        text_lower = transcript.lower()
        red_flags = []
        urgency_indicators = []
        sensitive_data_requests = []
        social_eng_tactics = []
        suspicious_phrases = []
        threat_score = 0

        # ── Urgency patterns ─────────────────────────────────────────────────
        urgency_patterns = [
            ("your account will be", "Account lockout threat"),
            ("immediate action required", "Immediate action pressure"),
            ("act now", "Time pressure tactic"),
            ("limited time", "Scarcity tactic"),
            ("within 24 hours", "Time-based urgency"),
            ("before it's too late", "Dread-based urgency"),
            ("suspended", "Suspension threat"),
            ("compromised", "Fear of breach"),
            ("unauthorized access", "Security scare tactic"),
            ("flagged for suspicious", "False security flag"),
        ]
        for pattern, label in urgency_patterns:
            if pattern in text_lower:
                urgency_indicators.append(f"{label}: '{pattern}'")
                threat_score += 8

        # ── Sensitive data requests ───────────────────────────────────────────
        data_patterns = [
            ("social security", "SSN"),
            ("credit card", "Credit Card"),
            ("card number", "Credit Card"),
            ("cvv", "CVV Code"),
            ("pin", "PIN"),
            ("password", "Password"),
            ("verification code", "OTP/Verification Code"),
            ("one-time", "OTP"),
            ("bank account", "Bank Account"),
            ("routing number", "Routing Number"),
            ("date of birth", "DOB"),
            ("mother's maiden", "Security Question"),
        ]
        for pattern, label in data_patterns:
            if pattern in text_lower:
                sensitive_data_requests.append(label)
                threat_score += 12

        # ── Social engineering ────────────────────────────────────────────────
        se_patterns = [
            ("i'm calling from", "Authority impersonation (cold call)"),
            ("microsoft", "Tech company impersonation"),
            ("irs", "Government impersonation"),
            ("amazon", "Retail impersonation"),
            ("your computer", "Tech support scam"),
            ("we have detected", "False detection claim"),
            ("you have won", "Prize scam"),
            ("inheritance", "Advance-fee fraud"),
        ]
        for pattern, label in se_patterns:
            if pattern in text_lower:
                social_eng_tactics.append(label)
                threat_score += 10

        # ── Naturalness estimate ──────────────────────────────────────────────
        # AI scripts tend to be longer sentences, no fillers
        words = transcript.split()
        avg_word_len = sum(len(w) for w in words) / max(len(words), 1)
        filler_words = sum(1 for w in words if w.lower() in {"uh", "um", "like", "you know", "actually", "hmm"})
        filler_ratio = filler_words / max(len(words), 1)
        # Human naturalness: fillers present = more natural
        naturalness = min(100, int(50 + filler_ratio * 200 - max(0, avg_word_len - 5) * 5))
        naturalness = max(0, naturalness)

        if red_flags:
            threat_score += 5 * len(red_flags)

        threat_score = min(100, threat_score)
        threat_level = _score_to_level(threat_score)

        if threat_score > 0:
            summary = (
                f"⚠️ Heuristic analysis detected {len(urgency_indicators)} urgency indicators, "
                f"{len(sensitive_data_requests)} sensitive data requests, and "
                f"{len(social_eng_tactics)} social engineering tactics. "
                f"Threat level: {threat_level}. (Activate Claude API for full AI analysis)"
            )
        else:
            summary = "✅ Heuristic analysis found no obvious vishing patterns. Enable Claude API for deeper semantic analysis."

        return ThreatReport(
            speech_naturalness_score=naturalness,
            threat_score=threat_score,
            overall_threat_level=threat_level,
            red_flags=red_flags,
            social_engineering_tactics=social_eng_tactics,
            urgency_indicators=urgency_indicators,
            sensitive_data_requests=sensitive_data_requests,
            suspicious_phrases=suspicious_phrases,
            mitre_techniques=[],
            summary=summary,
        )

    def get_history(self) -> List[Dict]:
        """Return all analysis reports as dicts."""
        with self._lock:
            return [r.to_dict() for r in self._history]

    def get_latest(self) -> Optional[Dict]:
        with self._lock:
            return self.last_report.to_dict() if self.last_report else None
