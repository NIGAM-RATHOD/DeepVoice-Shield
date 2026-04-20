"""
dashboard.py — Professional Tkinter Desktop Dashboard
DeepVoice Shield | Professional AI Voice Deepfake Detector

Dark-mode Tkinter UI with:
  - Live waveform canvas (custom drawn, no matplotlib lag)
  - Animated confidence arc meter
  - Color-coded threat badge with pulse animation
  - Scrollable transcript with red-flag highlighting
  - Claude analysis panel with flag list
  - Session statistics bar
  - Clean close handler
"""

import tkinter as tk
from tkinter import font as tkfont
import numpy as np
import time
import threading
import math

# ─── Color Palette ─────────────────────────────────────────────────────────────
C = {
    "bg":       "#080c14",
    "surface":  "#0f1623",
    "surface2": "#161e2e",
    "border":   "#1e2d45",
    "green":    "#22c55e",
    "lime":     "#84cc16",
    "amber":    "#f59e0b",
    "red":      "#ef4444",
    "purple":   "#7c3aed",
    "blue":     "#3b82f6",
    "text":     "#e2e8f0",
    "muted":    "#64748b",
}

THREAT_COLORS = {
    "CLEAR":    C["green"],
    "LOW":      C["lime"],
    "MEDIUM":   C["amber"],
    "HIGH":     C["red"],
    "CRITICAL": C["purple"],
}

THREAT_LABELS = {
    "CLEAR":    "✅  CLEAR — Human",
    "LOW":      "🟡  LOW — Monitor",
    "MEDIUM":   "⚠️  MEDIUM — Caution",
    "HIGH":     "🔴  HIGH — AI Likely",
    "CRITICAL": "🚨  CRITICAL — AI Deepfake",
}


class DeepVoiceDashboard:
    """Professional Tkinter dashboard for DeepVoice Shield."""

    WAVEFORM_W = 520
    WAVEFORM_H = 160
    ARC_SIZE   = 180

    def __init__(self, system):
        self.system = system
        self._alerted = False
        self._last_waveform = np.zeros(1000, dtype=np.float32)
        self._anim_angle = 0

        self.root = tk.Tk()
        self.root.title("🛡️ DeepVoice Shield v2.0")
        self.root.geometry("1100x680")
        self.root.configure(bg=C["bg"])
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._setup_fonts()
        self._build_ui()
        self._start_animations()

    def _setup_fonts(self):
        self.f_title  = tkfont.Font(family="Segoe UI", size=11, weight="bold")
        self.f_header = tkfont.Font(family="Segoe UI", size=9)
        self.f_mono   = tkfont.Font(family="Consolas", size=11, weight="bold")
        self.f_big    = tkfont.Font(family="Consolas", size=26, weight="bold")
        self.f_small  = tkfont.Font(family="Segoe UI", size=8)
        self.f_body   = tkfont.Font(family="Segoe UI", size=9)

    # ─── UI Build ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top header bar ────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg=C["surface"], height=52)
        hdr.pack(fill=tk.X, side=tk.TOP)
        hdr.pack_propagate(False)

        tk.Label(hdr, text="🛡️  DeepVoice Shield", bg=C["surface"],
                 fg=C["blue"], font=tkfont.Font(family="Segoe UI", size=14, weight="bold")
                 ).pack(side=tk.LEFT, padx=20, pady=12)

        self.lbl_status_dot = tk.Label(hdr, text="●", bg=C["surface"], fg=C["green"],
                                       font=tkfont.Font(family="Segoe UI", size=12))
        self.lbl_status_dot.pack(side=tk.RIGHT, padx=(0,8))
        self.lbl_status = tk.Label(hdr, text="LIVE", bg=C["surface"],
                                   fg=C["muted"], font=self.f_header)
        self.lbl_status.pack(side=tk.RIGHT)

        self.lbl_elapsed = tk.Label(hdr, text="00:00", bg=C["surface"],
                                    fg=C["muted"], font=self.f_header)
        self.lbl_elapsed.pack(side=tk.RIGHT, padx=24)

        # ── Main content ──────────────────────────────────────────────────────
        content = tk.Frame(self.root, bg=C["bg"])
        content.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        # Left column
        left = tk.Frame(content, bg=C["bg"])
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right column
        right = tk.Frame(content, bg=C["bg"], width=340)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(12, 0))
        right.pack_propagate(False)

        self._build_waveform_panel(left)
        self._build_stats_bar(left)
        self._build_meter_panel(right)
        self._build_transcript_panel(right)

    def _card(self, parent, title=None, **kw):
        frame = tk.Frame(parent, bg=C["surface"], bd=0, highlightthickness=1,
                         highlightbackground=C["border"], **kw)
        frame.pack(fill=tk.X, pady=(0, 10))
        if title:
            tk.Label(frame, text=title.upper(), bg=C["surface"],
                     fg=C["muted"], font=self.f_small).pack(anchor=tk.W, padx=14, pady=(10, 0))
        return frame

    def _build_waveform_panel(self, parent):
        card = self._card(parent, "Real-time Audio Waveform")
        self.waveform_canvas = tk.Canvas(
            card, width=self.WAVEFORM_W, height=self.WAVEFORM_H,
            bg=C["surface2"], bd=0, highlightthickness=0)
        self.waveform_canvas.pack(fill=tk.X, padx=12, pady=(4, 12))

    def _build_stats_bar(self, parent):
        card = self._card(parent, "Session Statistics")
        row = tk.Frame(card, bg=C["surface"])
        row.pack(fill=tk.X, padx=14, pady=(4, 14))

        stats = [
            ("Chunks", "lbl_chunks"),
            ("Avg Confidence", "lbl_avg"),
            ("Min Confidence", "lbl_min"),
            ("Alerts", "lbl_alerts"),
            ("Flags", "lbl_flags"),
        ]
        for label, attr in stats:
            col = tk.Frame(row, bg=C["surface"])
            col.pack(side=tk.LEFT, expand=True)
            lbl = tk.Label(col, text="—", bg=C["surface"],
                           fg=C["text"], font=self.f_mono)
            lbl.pack()
            tk.Label(col, text=label, bg=C["surface"],
                     fg=C["muted"], font=self.f_small).pack()
            setattr(self, attr, lbl)

    def _build_meter_panel(self, parent):
        card = self._card(parent, "Detection Confidence")
        card.pack(fill=tk.X)

        # Arc canvas
        self.arc_canvas = tk.Canvas(card, width=self.ARC_SIZE, height=self.ARC_SIZE,
                                    bg=C["surface"], bd=0, highlightthickness=0)
        self.arc_canvas.pack(pady=(8, 0))

        # Draw background arc
        self._arc_bg = self.arc_canvas.create_arc(
            20, 20, self.ARC_SIZE-20, self.ARC_SIZE-20,
            start=150, extent=-300, style=tk.ARC,
            outline=C["surface2"], width=16)
        self._arc_fg = self.arc_canvas.create_arc(
            20, 20, self.ARC_SIZE-20, self.ARC_SIZE-20,
            start=150, extent=-270, style=tk.ARC,
            outline=C["green"], width=16)
        self._arc_pct = self.arc_canvas.create_text(
            self.ARC_SIZE//2, self.ARC_SIZE//2 - 8,
            text="100%", fill=C["text"],
            font=self.f_big)
        self._arc_sub = self.arc_canvas.create_text(
            self.ARC_SIZE//2, self.ARC_SIZE//2 + 20,
            text="HUMAN", fill=C["muted"], font=self.f_small)

        # Threat badge
        self.lbl_threat = tk.Label(card, text="✅  CLEAR — Human",
                                   bg=C["green"] + "33", fg=C["green"],
                                   font=tkfont.Font(family="Segoe UI", size=10, weight="bold"),
                                   padx=16, pady=6)
        self.lbl_threat.pack(pady=(8, 12))

    def _build_transcript_panel(self, parent):
        card = self._card(parent, "Live Transcript")
        card.pack(fill=tk.BOTH, expand=True, pady=(0, 0))

        self.transcript_text = tk.Text(
            card, height=8, bg=C["surface2"], fg=C["text"],
            font=self.f_body, bd=0, highlightthickness=0,
            wrap=tk.WORD, relief=tk.FLAT)
        self.transcript_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 0))
        self.transcript_text.tag_config("flag", foreground=C["red"])
        self.transcript_text.tag_config("ok",   foreground=C["text"])

        tk.Label(card, text="CLAUDE RED FLAGS", bg=C["surface"],
                 fg=C["muted"], font=self.f_small).pack(anchor=tk.W, padx=14, pady=(8, 0))
        self.flags_text = tk.Text(
            card, height=5, bg=C["surface2"], fg=C["red"],
            font=self.f_body, bd=0, highlightthickness=0,
            wrap=tk.WORD, relief=tk.FLAT)
        self.flags_text.pack(fill=tk.X, padx=12, pady=(4, 12))

    # ─── Animation Loop ────────────────────────────────────────────────────────

    def _start_animations(self):
        self._anim_thread = threading.Thread(target=self._anim_loop, daemon=True)
        self._anim_thread.start()
        self._tick_elapsed()

    def _anim_loop(self):
        while True:
            try:
                self._draw_waveform()
            except Exception:
                pass
            time.sleep(0.05)  # 20 fps

    def _tick_elapsed(self):
        elapsed = int(time.time() - self.system.session.stats.start_time)
        m, s = divmod(elapsed, 60)
        self.lbl_elapsed.config(text=f"{m:02d}:{s:02d}")
        self.root.after(1000, self._tick_elapsed)

    def _draw_waveform(self):
        """Draw waveform on canvas using tkinter lines."""
        w = self.waveform_canvas.winfo_width() or self.WAVEFORM_W
        h = self.WAVEFORM_H
        data = self._last_waveform

        self.waveform_canvas.delete("wave")
        if len(data) < 2:
            return

        # Downsample
        n_pts = min(len(data), w)
        idx   = np.linspace(0, len(data)-1, n_pts).astype(int)
        pts   = data[idx]

        mid = h // 2
        scale = mid * 0.8

        coords = []
        for i, v in enumerate(pts):
            x = int(i * w / n_pts)
            y = int(mid - v * scale)
            coords.extend([x, y])

        if len(coords) >= 4:
            self.waveform_canvas.create_line(*coords, fill=C["blue"],
                                             width=1.5, smooth=True, tag="wave")

    # ─── Data Update ───────────────────────────────────────────────────────────

    def update_data(self, waveform, confidence, transcript, red_flags,
                    threat_level="CLEAR", breakdown=None, session_stats=None):
        """Called from analysis thread — schedules GUI update on main thread."""
        self.root.after(0, lambda: self._apply_update(
            waveform, confidence, transcript, red_flags,
            threat_level, breakdown or {}, session_stats or {}))

    def _apply_update(self, waveform, confidence, transcript, red_flags,
                      threat_level, breakdown, session_stats):
        # Waveform
        if waveform is not None and len(waveform) > 0:
            self._last_waveform = waveform

        # Arc meter
        extent = -300 * (confidence / 100.0)
        color  = THREAT_COLORS.get(threat_level, C["green"])
        self.arc_canvas.itemconfig(self._arc_fg, extent=extent, outline=color)
        self.arc_canvas.itemconfig(self._arc_pct, text=f"{confidence:.0f}%")
        self.arc_canvas.itemconfig(self._arc_sub,
                                   text="HUMAN" if confidence >= 60 else "AI ⚠️",
                                   fill=color)

        # Threat badge
        badge_text = THREAT_LABELS.get(threat_level, "CLEAR")
        self.lbl_threat.config(text=badge_text, fg=color, bg=color + "22")

        # Stats bar
        s = session_stats
        if s:
            self.lbl_chunks.config(text=str(s.get("total_chunks", "—")))
            self.lbl_avg.config(text=f"{s.get('avg_confidence', 0):.0f}%")
            self.lbl_min.config(text=f"{s.get('min_confidence', 100):.0f}%")
            self.lbl_alerts.config(text=str(s.get("alert_count", 0)))
            self.lbl_flags.config(text=str(s.get("total_flags", 0)))

        # Transcript
        self.transcript_text.config(state=tk.NORMAL)
        self.transcript_text.delete(1.0, tk.END)
        self.transcript_text.insert(tk.END, transcript or "Waiting for speech...", "ok")
        self.transcript_text.config(state=tk.DISABLED)

        # Red flags
        self.flags_text.config(state=tk.NORMAL)
        self.flags_text.delete(1.0, tk.END)
        if red_flags:
            for f in red_flags:
                self.flags_text.insert(tk.END, f"⚑ {f}\n", "")
        else:
            self.flags_text.insert(tk.END, "No flags detected.", "")
        self.flags_text.config(state=tk.DISABLED)

        # Alert popup
        if confidence < 60 and not self._alerted:
            self._alerted = True
            self._show_alert(threat_level)
        elif confidence >= 65:
            self._alerted = False

    def _show_alert(self, level):
        win = tk.Toplevel(self.root)
        win.title("⚠️ DeepVoice Alert")
        win.geometry("420x200")
        win.configure(bg=C["surface"])
        win.grab_set()

        color = THREAT_COLORS.get(level, C["red"])
        tk.Label(win, text="🚨 DEEPFAKE VOICE DETECTED",
                 bg=C["surface"], fg=color,
                 font=tkfont.Font(family="Segoe UI", size=13, weight="bold")
                 ).pack(pady=(24, 8))
        tk.Label(win, text="Human confidence dropped below 60%.\nDo NOT share personal, financial, or security information.",
                 bg=C["surface"], fg=C["text"],
                 font=tkfont.Font(family="Segoe UI", size=10),
                 justify=tk.CENTER).pack(pady=4)
        tk.Button(win, text="Acknowledge", command=win.destroy,
                  bg=color, fg="white",
                  font=tkfont.Font(family="Segoe UI", size=10, weight="bold"),
                  relief=tk.FLAT, padx=20, pady=6,
                  cursor="hand2").pack(pady=20)

    def run(self):
        self.root.mainloop()

    def on_close(self):
        self.system.stop()
        self.root.destroy()
