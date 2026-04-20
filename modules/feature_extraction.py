"""
feature_extraction.py — Advanced Acoustic Feature Extractor
DeepVoice Shield | Professional AI Voice Deepfake Detector

Extracts 50-dimensional feature vectors from audio chunks covering:
  - MFCCs (mean + std + delta)
  - Pitch analysis (jitter, shimmer, micro-variations)
  - Spectral shape (centroid, rolloff, flatness, contrast, bandwidth)
  - Harmonic/percussive separation ratio
  - Voice activity / breathing patterns
  - SNR estimation
  - Zero-crossing rate
  - Chroma features
"""

import numpy as np
import librosa
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Total feature vector dimension: 56
FEATURE_DIM = 56


def _safe_mean(arr):
    return float(np.mean(arr)) if len(arr) > 0 else 0.0


def _safe_std(arr):
    return float(np.std(arr)) if len(arr) > 1 else 0.0


def extract_mfcc_features(y, sr):
    """13 MFCCs × (mean + std) = 26 features."""
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
    mfcc_mean = np.mean(mfccs, axis=1)  # (13,)
    mfcc_std  = np.std(mfccs,  axis=1)  # (13,)
    return mfcc_mean, mfcc_std          # 26 total


def extract_delta_mfcc_features(y, sr):
    """Delta MFCCs capture rate-of-change — AI voices lack natural transitions."""
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
    delta = librosa.feature.delta(mfccs)
    return np.mean(np.abs(delta), axis=1)  # (13,) — but we pick only 4 to save space
    # We return first 4 delta means as a compact summary


def extract_pitch_features(y, sr):
    """Pitch jitter, shimmer proxy, and range — AI voices have suspiciously smooth pitch."""
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr, hop_length=512)
    # Select pitch with highest magnitude per frame
    pitch_vals = []
    for t in range(pitches.shape[1]):
        idx = magnitudes[:, t].argmax()
        p = pitches[idx, t]
        if p > 50:  # Valid voiced pitch range
            pitch_vals.append(p)

    if len(pitch_vals) > 2:
        pitch_vals = np.array(pitch_vals)
        pitch_mean  = _safe_mean(pitch_vals)
        pitch_std   = _safe_std(pitch_vals)
        pitch_range = float(pitch_vals.max() - pitch_vals.min())
        # Jitter: mean absolute frame-to-frame pitch change / mean pitch (%)
        jitter = float(np.mean(np.abs(np.diff(pitch_vals))) / (pitch_mean + 1e-8))
        # Shimmer proxy: amplitude variation in voiced frames
        rms = librosa.feature.rms(y=y, hop_length=512)[0]
        shimmer = _safe_std(rms) / (_safe_mean(rms) + 1e-8)
    else:
        pitch_mean = pitch_std = pitch_range = jitter = shimmer = 0.0

    return [pitch_mean, pitch_std, pitch_range, jitter, shimmer]  # 5 features


def extract_spectral_features(y, sr):
    """7 spectral shape features."""
    cent     = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=512)[0]
    rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=512)[0]
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=512)[0]
    bw       = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=512)[0]
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=4, hop_length=512)

    return [
        _safe_mean(cent),
        _safe_std(cent),
        _safe_mean(rolloff),
        _safe_mean(flatness),      # Low flatness = tonal; AI voices are very tonal
        _safe_mean(bw),
        _safe_mean(contrast[0]),   # Low-band contrast
        _safe_mean(contrast[-1]),  # High-band contrast
    ]  # 7 features


def extract_harmonic_features(y, sr):
    """Harmonic vs percussive ratio — humans have natural percussive transients (breathing, plosives)."""
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    harmonic_energy    = float(np.mean(y_harmonic**2))
    percussive_energy  = float(np.mean(y_percussive**2))
    hp_ratio = harmonic_energy / (percussive_energy + 1e-8)
    return [harmonic_energy, percussive_energy, hp_ratio]  # 3 features


def extract_voice_activity_features(y, sr):
    """Voice activity, silence ratio, energy dynamics — human breathing creates micro-silences."""
    rms      = librosa.feature.rms(y=y, hop_length=512)[0]
    zcr      = librosa.feature.zero_crossing_rate(y, hop_length=512)[0]

    rms_mean     = _safe_mean(rms)
    rms_std      = _safe_std(rms)
    silence_ratio = float(np.sum(rms < 0.01) / (len(rms) + 1e-8))
    zcr_mean     = _safe_mean(zcr)
    zcr_std      = _safe_std(zcr)

    # Dynamic range proxy
    dynamic_range = float(np.percentile(rms, 90) - np.percentile(rms, 10)) if len(rms) > 10 else 0.0

    return [rms_mean, rms_std, silence_ratio, zcr_mean, zcr_std, dynamic_range]  # 6 features


def extract_snr_features(y, sr):
    """Signal-to-noise estimation — pure AI TTS often has zero background noise."""
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    signal_power = float(np.mean(rms**2))
    noise_power  = float(np.var(rms))

    if signal_power > 0 and noise_power > 0:
        snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
    else:
        snr = 0.0

    # Noise floor estimate (bottom 10th percentile of energy)
    noise_floor = float(np.percentile(rms, 10)) if len(rms) > 10 else 0.0

    return [snr, noise_floor]  # 2 features


def extract_chroma_features(y, sr):
    """Chroma + tonnetz — 5 features capturing tonal/vowel space structure."""
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=512)
    chroma_mean  = _safe_mean(chroma.flatten())
    chroma_std   = _safe_std(chroma.flatten())
    chroma_max   = float(np.max(chroma)) if chroma.size > 0 else 0.0
    return [chroma_mean, chroma_std, chroma_max]  # 3 features


def extract_features(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Master feature extraction function.
    Returns a flat np.ndarray of shape (FEATURE_DIM,) = (56,).

    Feature layout:
      [0:13]   MFCC mean      (13)
      [13:26]  MFCC std       (13)
      [26:29]  Delta MFCC avg (3, first 3 delta means)
      [29:34]  Pitch features  (5: mean, std, range, jitter, shimmer)
      [34:41]  Spectral shape  (7)
      [41:44]  Harmonic/percussive (3)
      [44:50]  Voice activity  (6)
      [50:52]  SNR             (2)
      [52:55]  Chroma          (3)
      [55]     Overall loudness LUFS proxy (1)
    """
    # Ensure mono float32
    if y.ndim > 1:
        y = librosa.to_mono(y)
    y = y.astype(np.float32)

    # Guard: pad short clips
    min_len = int(sr * 0.5)
    if len(y) < min_len:
        y = np.pad(y, (0, min_len - len(y)))

    # Normalize amplitude
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    try:
        mfcc_mean, mfcc_std = extract_mfcc_features(y, sr)
        delta_summary = extract_delta_mfcc_features(y, sr)[:3]
        pitch_feats   = extract_pitch_features(y, sr)
        spectral_feats = extract_spectral_features(y, sr)
        harmonic_feats = extract_harmonic_features(y, sr)
        vad_feats      = extract_voice_activity_features(y, sr)
        snr_feats      = extract_snr_features(y, sr)
        chroma_feats   = extract_chroma_features(y, sr)
        loudness       = [float(np.mean(np.abs(y)))]

        features = np.concatenate([
            mfcc_mean,      # 13
            mfcc_std,       # 13
            delta_summary,  # 3
            pitch_feats,    # 5
            spectral_feats, # 7
            harmonic_feats, # 3
            vad_feats,      # 6
            snr_feats,      # 2
            chroma_feats,   # 3
            loudness,       # 1
        ]).astype(np.float32)  # total: 56

        # Replace NaN/Inf
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features

    except Exception as e:
        print(f"[FeatureExtraction] Error: {e}")
        return np.zeros(FEATURE_DIM, dtype=np.float32)
