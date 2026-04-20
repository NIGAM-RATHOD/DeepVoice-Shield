"""
audio_capture.py — Professional Audio Capture Module
DeepVoice Shield | Professional AI Voice Deepfake Detector

Supports:
  - Real-time microphone capture with PyAudio (streaming callback)
  - File-based capture (.wav, .mp3, .ogg, .flac, .m4a) with pydub
  - Auto device enumeration and selection
  - Thread-safe rolling buffer with overlap
  - Whisper-based STT using SpeechRecognition bridge
  - Noise gate to prevent analysis of empty frames
"""

import pyaudio
import numpy as np
import threading
import time
import io
import os
from abc import ABC, abstractmethod
from typing import Tuple, Optional, List
from scipy.io import wavfile
import soundfile as sf
import speech_recognition as sr

# ─── Constants ────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 16000      # Hz — Whisper's native rate
FORMAT        = pyaudio.paFloat32
CHANNELS      = 1
FRAME_SIZE    = 1024       # PyAudio callback frames
NOISE_GATE_DB = -45.0      # dBFS below which frame is considered silence


def _rms_dbfs(data: np.ndarray) -> float:
    """Compute RMS level in dBFS."""
    rms = np.sqrt(np.mean(data**2))
    if rms < 1e-10:
        return -100.0
    return 20.0 * np.log10(rms)


# ─── Base Class ───────────────────────────────────────────────────────────────

class BaseAudioCapture(ABC):
    """Abstract base for all audio capture sources."""

    def __init__(self, chunk_duration: float = 3.0):
        self.chunk_duration  = chunk_duration
        self.sample_rate     = SAMPLE_RATE
        self.chunk_samples   = int(self.sample_rate * self.chunk_duration)
        self._recognizer     = sr.Recognizer()
        self._recognizer.energy_threshold = 300
        self._lock           = threading.Lock()
        self._latest_chunk   = np.zeros(self.chunk_samples, dtype=np.float32)
        self._is_running     = False
        self._bytes_captured = 0

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    def get_latest_chunk(self) -> Tuple[Optional[np.ndarray], int]:
        with self._lock:
            chunk = self._latest_chunk.copy()
        level = _rms_dbfs(chunk)
        if level < NOISE_GATE_DB:
            return None, self.sample_rate
        return chunk, self.sample_rate

    def get_transcript(self, audio_data: np.ndarray, rate: int) -> str:
        """Convert audio chunk to text via Whisper (SpeechRecognition bridge)."""
        try:
            # Clamp to [-1, 1] and convert to int16
            audio_data = np.clip(audio_data, -1.0, 1.0)
            audio_int16 = (audio_data * 32767).astype(np.int16)

            buf = io.BytesIO()
            wavfile.write(buf, rate, audio_int16)
            buf.seek(0)

            with sr.AudioFile(buf) as source:
                audio_obj = self._recognizer.record(source)

            # Use Whisper tiny for speed; swap "small" for better accuracy
            text = self._recognizer.recognize_whisper(
                audio_obj,
                model="tiny",
                language="english",
            )
            return text.strip()
        except sr.UnknownValueError:
            return ""
        except Exception as e:
            print(f"[STT] Error: {e}")
            return ""

    @property
    def is_running(self) -> bool:
        return self._is_running


# ─── Real-time Microphone Capture ─────────────────────────────────────────────

class RealtimeAudioCapture(BaseAudioCapture):
    """
    Captures microphone input via PyAudio streaming callback.
    Uses a rolling ring buffer so get_latest_chunk() always
    returns the most recent `chunk_duration` seconds.
    """

    def __init__(self, chunk_duration: float = 3.0, device_index: Optional[int] = None):
        super().__init__(chunk_duration)
        self.device_index = device_index
        self._pa          = pyaudio.PyAudio()
        self._stream      = None
        self._ring_buffer = np.zeros(self.chunk_samples, dtype=np.float32)

        if self.device_index is None:
            self.device_index = self._select_default_input()

    def _select_default_input(self) -> Optional[int]:
        """Enumerate audio devices and return best input index."""
        try:
            info = self._pa.get_default_input_device_info()
            idx = int(info["index"])
            name = info.get("name", "Unknown")
            print(f"[AudioCapture] Default input: [{idx}] {name}")
            return idx
        except Exception:
            print("[AudioCapture] No default input device found.")
            return None

    @staticmethod
    def list_input_devices() -> List[dict]:
        """Return list of available input devices."""
        pa = pyaudio.PyAudio()
        devices = []
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                devices.append({
                    "index": i,
                    "name": info["name"],
                    "channels": info["maxInputChannels"],
                    "sample_rate": int(info["defaultSampleRate"]),
                })
        pa.terminate()
        return devices

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio stream callback — runs in a separate C-level thread."""
        audio = np.frombuffer(in_data, dtype=np.float32).copy()
        with self._lock:
            self._ring_buffer = np.roll(self._ring_buffer, -len(audio))
            self._ring_buffer[-len(audio):] = audio
            self._latest_chunk = self._ring_buffer.copy()
        self._bytes_captured += len(in_data)
        return (in_data, pyaudio.paContinue)

    def start(self) -> None:
        if self._is_running:
            return
        self._stream = self._pa.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=self.sample_rate,
            input=True,
            input_device_index=self.device_index,
            frames_per_buffer=FRAME_SIZE,
            stream_callback=self._audio_callback,
        )
        self._stream.start_stream()
        self._is_running = True
        print(f"[AudioCapture] ✓ Microphone stream started (device={self.device_index}, {self.sample_rate}Hz)")

    def stop(self) -> None:
        self._is_running = False
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        self._pa.terminate()
        print("[AudioCapture] Microphone stream stopped.")


# ─── File-based Capture ───────────────────────────────────────────────────────

class FileAudioCapture(BaseAudioCapture):
    """
    Simulates real-time processing from a pre-recorded audio file.
    Supports .wav, .mp3, .ogg, .flac, .m4a via soundfile + pydub fallback.
    """

    def __init__(self, filepath: str, chunk_duration: float = 3.0):
        super().__init__(chunk_duration)
        self.filepath      = filepath
        self._data         = np.zeros(self.chunk_samples, dtype=np.float32)
        self._current_idx  = 0
        self._play_thread  = None
        self.total_samples = 0
        self.progress      = 0.0  # 0.0 – 1.0

        self._load_file(filepath)

    def _load_file(self, path: str) -> None:
        """Load audio file; resample to SAMPLE_RATE if needed."""
        ext = os.path.splitext(path)[1].lower()
        print(f"[AudioCapture] Loading file: {os.path.basename(path)}")

        try:
            # soundfile handles wav, flac, ogg, aiff
            data, file_sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception:
            # pydub fallback for mp3, m4a, etc.
            try:
                from pydub import AudioSegment
                audio_seg = AudioSegment.from_file(path)
                audio_seg = audio_seg.set_channels(1).set_frame_rate(SAMPLE_RATE)
                samples = np.array(audio_seg.get_array_of_samples(), dtype=np.float32)
                data = samples / (2**15)  # normalize int16
                file_sr = SAMPLE_RATE
            except Exception as e:
                raise RuntimeError(f"Cannot load audio file '{path}': {e}")

        # Convert to mono
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        # Resample to target rate
        if file_sr != SAMPLE_RATE:
            try:
                import librosa
                data = librosa.resample(data, orig_sr=file_sr, target_sr=SAMPLE_RATE)
                print(f"[AudioCapture] Resampled {file_sr}→{SAMPLE_RATE}Hz")
            except Exception as e:
                print(f"[AudioCapture] Resample failed: {e}")

        self._data = data.astype(np.float32)
        self.total_samples = len(self._data)
        duration = self.total_samples / SAMPLE_RATE
        print(f"[AudioCapture] ✓ File loaded: {duration:.1f}s, {self.total_samples} samples")

    def start(self) -> None:
        if self._is_running:
            return
        self._is_running = True
        self._play_thread = threading.Thread(target=self._simulate_realtime, daemon=True)
        self._play_thread.start()
        print("[AudioCapture] File playback simulation started.")

    def _simulate_realtime(self) -> None:
        """Feed chunks at real-time speed, overlapping by 50%."""
        step = int(self.sample_rate * self.chunk_duration * 0.5)  # 50% overlap

        while self._is_running and self._current_idx < self.total_samples:
            end_idx = min(self._current_idx + self.chunk_samples, self.total_samples)
            chunk   = self._data[self._current_idx:end_idx].copy()

            # Pad last chunk
            if len(chunk) < self.chunk_samples:
                chunk = np.pad(chunk, (0, self.chunk_samples - len(chunk)))

            with self._lock:
                self._latest_chunk = chunk

            self._current_idx  += step
            self.progress = min(1.0, self._current_idx / max(self.total_samples, 1))
            time.sleep(self.chunk_duration * 0.5)  # real-time pacing

        print("[AudioCapture] File playback complete.")
        self._is_running = False

    def stop(self) -> None:
        self._is_running = False

    @property
    def duration_seconds(self) -> float:
        return self.total_samples / SAMPLE_RATE
