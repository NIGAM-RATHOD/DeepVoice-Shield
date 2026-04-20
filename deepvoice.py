"""
DeepVoice Shield v2.0 — Main Entry Point
=========================================
Real-time AI voice deepfake detector for vishing call protection.

Usage:
  python deepvoice.py --realtime              # Microphone (Tkinter UI)
  python deepvoice.py --realtime --web        # Microphone (Web Dashboard)
  python deepvoice.py --file call.wav         # File analysis (Tkinter UI)
  python deepvoice.py --file call.wav --web   # File analysis (Web Dashboard)
  python deepvoice.py --list-devices          # Show audio input devices
  python deepvoice.py --retrain               # Force retrain ML model
"""

import argparse
import sys
import os
import time
import threading
import webbrowser
from dotenv import load_dotenv

# ── Rich CLI ──────────────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.live import Live
    from rich.text import Text
    from rich import box
    console = Console()
    RICH = True
except ImportError:
    RICH = False
    class Console:
        def print(self, *a, **k): print(*a)
    console = Console()

# ── Internal modules ──────────────────────────────────────────────────────────
from modules.audio_capture import RealtimeAudioCapture, FileAudioCapture
from modules.feature_extraction import extract_features
from modules.ml_model import DeepVoiceModel
from modules.claude_analysis import ClaudeAnalyzer
from modules.session_manager import SessionManager
from modules.threat_scorer import ThreatScorer

load_dotenv()

# ─── Constants ────────────────────────────────────────────────────────────────
VERSION        = "2.0.0"
CHUNK_DURATION = 3.0    # seconds per analysis chunk
CLAUDE_INTERVAL = 30.0  # seconds between Claude analyses
WEB_PORT       = 5050
WEB_HOST       = "127.0.0.1"


# ─── Core System ──────────────────────────────────────────────────────────────

class DeepVoiceSystem:
    """
    Orchestrates audio capture → feature extraction → ML inference
    → Claude semantic analysis → UI updates.
    """

    def __init__(self, mode: str, target: str = None, use_web: bool = False):
        self.mode     = mode
        self.target   = target
        self.use_web  = use_web
        self.running  = False

        self.latest_breakdown = {}

        # ── Components ───────────────────────────────────────────────────────
        console.print("[bold cyan]🛡️  DeepVoice Shield v2.0 — Initializing...[/]" if RICH
                      else "DeepVoice Shield v2.0 — Initializing...")

        console.print("  [yellow]→ Loading ML ensemble model...[/]" if RICH else "  → Loading ML ensemble...")
        self.ml_model = DeepVoiceModel()

        console.print("  [yellow]→ Initializing Claude analyzer...[/]" if RICH else "  → Claude analyzer...")
        self.claude   = ClaudeAnalyzer()

        self.scorer   = ThreatScorer()

        source_label = target or "microphone"
        self.session  = SessionManager(mode=mode, source=source_label)

        # ── Audio source ─────────────────────────────────────────────────────
        console.print(f"  [yellow]→ Setting up audio capture ({mode})...[/]" if RICH
                      else f"  → Audio capture ({mode})...")
        if mode == "realtime":
            self.capture = RealtimeAudioCapture(chunk_duration=CHUNK_DURATION)
        else:
            self.capture = FileAudioCapture(target, chunk_duration=CHUNK_DURATION)

        # ── Dashboard ────────────────────────────────────────────────────────
        self.dashboard  = None
        self._analysis_thread = None
        self._claude_thread   = None
        self._accumulated_text = ""
        self._last_claude_time = 0.0
        self._current_threat   = "CLEAR"
        self._current_flags: list = []

    def start(self):
        self.running = True

        # Start audio capture
        self.capture.start()

        # Start analysis loop
        self._analysis_thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self._analysis_thread.start()

        if self.use_web:
            self._start_web()
        else:
            self._start_tkinter()

        # On close
        self.running = False
        self.capture.stop()
        path = self.session.save_report()
        console.print(f"\n[green]✓ Session report saved → {path}[/]" if RICH
                      else f"\n✓ Session report saved → {path}")

    def _start_tkinter(self):
        from modules.dashboard import DeepVoiceDashboard
        self.dashboard = DeepVoiceDashboard(self)
        self.dashboard.run()

    def _start_web(self):
        from modules.web_dashboard import run_server
        run_server(self, host=WEB_HOST, port=WEB_PORT)
        url = f"http://{WEB_HOST}:{WEB_PORT}"
        console.print(f"\n[bold green]✓ Web dashboard → {url}[/]\n" if RICH
                      else f"\n✓ Web dashboard → {url}\n")
        time.sleep(1.5)
        webbrowser.open(url)
        # Keep running until Ctrl+C
        try:
            while self.running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            console.print("\n[yellow]Shutting down...[/]" if RICH else "\nShutting down...")
            self.running = False

    def _analysis_loop(self):
        while self.running:
            chunk, sample_rate = self.capture.get_latest_chunk()

            if chunk is not None and len(chunk) > 0:
                # 1. Feature extraction
                features = extract_features(chunk, sample_rate)

                # 2. ML prediction with breakdown
                result = self.ml_model.predict_with_breakdown(features)
                confidence = result["confidence"]
                self.latest_breakdown = result.get("breakdown", {})

                # 3. STT transcript
                text = self.capture.get_transcript(chunk, sample_rate)
                if text.strip():
                    self._accumulated_text += " " + text

                # 4. Compute threat score
                ts = self.scorer.score(
                    acoustic_confidence=confidence,
                    semantic_threat_score=self._get_semantic_score(),
                    red_flags=self._current_flags,
                    breakdown=self.latest_breakdown,
                )
                self._current_threat = ts.threat_level

                # 5. Session recording
                self.session.record_chunk(
                    confidence=confidence,
                    transcript=text,
                    threat_level=ts.threat_level,
                    flags_count=len(self._current_flags),
                    breakdown=self.latest_breakdown,
                )

                # 6. Dashboard update
                if self.dashboard:
                    self.dashboard.update_data(
                        waveform=chunk,
                        confidence=confidence,
                        transcript=self._accumulated_text[-800:],
                        red_flags=self._current_flags,
                        threat_level=ts.threat_level,
                        breakdown=self.latest_breakdown,
                        session_stats=self.session.get_stats(),
                    )

                # 7. CLI status
                self._print_cli_status(confidence, ts.threat_level)

                # 8. Schedule Claude analysis
                now = time.time()
                if now - self._last_claude_time >= CLAUDE_INTERVAL and self._accumulated_text.strip():
                    self._last_claude_time = now
                    self._run_claude_async()

            time.sleep(0.4)

    def _get_semantic_score(self) -> float:
        latest = self.claude.get_latest()
        if latest:
            return float(latest.get("threat_score", 0))
        return 0.0

    def _run_claude_async(self):
        def _work():
            report = self.claude.analyze_transcript(self._accumulated_text)
            if report:
                self._current_flags = report.red_flags + report.urgency_indicators
                self.session.record_claude_report(report.to_dict())
                console.print(
                    f"[magenta]🤖 Claude → Naturalness: {report.speech_naturalness_score}% | "
                    f"Threat: {report.overall_threat_level} | "
                    f"Flags: {len(report.red_flags)}[/]"
                    if RICH else
                    f"Claude → Naturalness:{report.speech_naturalness_score}% Threat:{report.overall_threat_level}"
                )

        t = threading.Thread(target=_work, daemon=True)
        t.start()

    def _print_cli_status(self, confidence: float, threat: str):
        colors = {
            "CLEAR": "green", "LOW": "yellow",
            "MEDIUM": "yellow", "HIGH": "red", "CRITICAL": "bold red",
        }
        color = colors.get(threat, "white")
        if RICH:
            console.print(
                f"  [{color}]▶ Confidence: {confidence:.1f}% | Threat: {threat} | "
                f"Chunks: {self.session.stats.total_chunks}[/]"
            )

    def stop(self):
        self.running = False


# ─── CLI ──────────────────────────────────────────────────────────────────────

def print_banner():
    if RICH:
        console.print(Panel.fit(
            "[bold blue]DeepVoice Shield[/] [white]v2.0.0[/]\n"
            "[dim]Real-time AI Voice Deepfake Detector for Vishing Protection[/]\n"
            "[dim]─────────────────────────────────────────────────────────[/]\n"
            "[yellow]⚠️  Legal Use Only — Only analyze calls you are party to[/]",
            border_style="blue", padding=(1, 4)
        ))
    else:
        print("=" * 60)
        print("  DeepVoice Shield v2.0 — AI Voice Deepfake Detector")
        print("  Legal Use Only | Analyze only calls you are party to")
        print("=" * 60)


def list_devices():
    devices = RealtimeAudioCapture.list_input_devices()
    if RICH:
        t = Table(title="Available Audio Input Devices", box=box.ROUNDED, border_style="blue")
        t.add_column("Index", style="cyan", width=7)
        t.add_column("Name", style="white")
        t.add_column("Channels", justify="center")
        t.add_column("Sample Rate", justify="center")
        for d in devices:
            t.add_row(str(d["index"]), d["name"], str(d["channels"]), str(d["sample_rate"]))
        console.print(t)
    else:
        for d in devices:
            print(f"  [{d['index']}] {d['name']}  (ch={d['channels']}, sr={d['sample_rate']})")


def main():
    print_banner()

    parser = argparse.ArgumentParser(
        prog="deepvoice.py",
        description="DeepVoice Shield — AI Voice Deepfake Detector",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--realtime",      action="store_true",  help="Capture from microphone in real-time")
    group.add_argument("--file",          type=str, metavar="PATH", help="Analyze a pre-recorded audio file")
    group.add_argument("--list-devices",  action="store_true",  help="List audio input devices and exit")
    group.add_argument("--retrain",       action="store_true",  help="Force retrain the ML model and exit")

    parser.add_argument("--web",     action="store_true",  help="Use web dashboard instead of Tkinter")
    parser.add_argument("--device",  type=int, default=None, metavar="N", help="Audio input device index")
    parser.add_argument("--port",    type=int, default=WEB_PORT,  help=f"Web dashboard port (default {WEB_PORT})")

    args = parser.parse_args()

    # ── List devices ──────────────────────────────────────────────────────────
    if args.list_devices:
        list_devices()
        return

    # ── Retrain ───────────────────────────────────────────────────────────────
    if args.retrain:
        console.print("[yellow]Forcing model retrain...[/]" if RICH else "Forcing model retrain...")
        m = DeepVoiceModel()
        m.retrain()
        console.print("[green]✓ Done.[/]" if RICH else "Done.")
        return

    # ── Require a mode ────────────────────────────────────────────────────────
    if not args.realtime and not args.file:
        parser.print_help()
        sys.exit(0)

    mode   = "realtime" if args.realtime else "file"
    target = args.file

    if mode == "file":
        if not target:
            console.print("[red]--file requires a path[/]" if RICH else "--file requires a path")
            sys.exit(1)
        if not os.path.exists(target):
            console.print(f"[red]File not found: {target}[/]" if RICH else f"File not found: {target}")
            sys.exit(1)

    try:
        system = DeepVoiceSystem(mode=mode, target=target, use_web=args.web)
        system.start()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/]" if RICH else "\nInterrupted.")
    except Exception as e:
        console.print(f"[red]Fatal error: {e}[/]" if RICH else f"Fatal error: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
