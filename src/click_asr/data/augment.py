"""On-the-fly 8 kHz South African telephony & noise augmentation.

Simulates real PSTN / call-center narrowband telephony channels (matching Lwazi-8k):
1. Narrowband 8 kHz resampling (16 kHz -> 8 kHz -> 16 kHz) with optional 300-3400 Hz
   PSTN bandpass filtering.
2. Authentic G.711 mu-law (mu=255) 8-bit logarithmic companding quantization.
3. Additive telephony background noise at configurable SNR (default 10-25 dB).
4. Random mild gain perturbation with peak-safe clipping.

Pure NumPy + SciPy so it runs identically on macOS CPU and Linux CUDA workers with
zero external codec binary dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt


@dataclass(frozen=True)
class TelephonyAugmentConfig:
    """Configuration for Stage 2 on-the-fly telephony augmentation."""

    prob: float = 0.20
    target_sr: int = 16000
    telephony_sr: int = 8000
    bandpass_low_hz: float = 300.0
    bandpass_high_hz: float = 3400.0
    apply_bandpass: bool = True
    apply_mulaw: bool = True
    mulaw_mu: int = 255
    noise_prob: float = 0.85
    snr_db_min: float = 10.0
    snr_db_max: float = 25.0
    gain_db_min: float = -6.0
    gain_db_max: float = 4.0


def resample_audio(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Resample 1D float32 audio cleanly using polyphase filtering."""
    wav = np.asarray(waveform, dtype=np.float32)
    if orig_sr == target_sr or wav.size == 0:
        return wav.copy()
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(wav, up, down).astype(np.float32)
    return resampled


def apply_narrowband_8k(
    waveform: np.ndarray,
    *,
    orig_sr: int = 16000,
    telephony_sr: int = 8000,
    bandpass_low_hz: float = 300.0,
    bandpass_high_hz: float = 3400.0,
    apply_bandpass: bool = True,
) -> np.ndarray:
    """Downsample to 8 kHz (with optional 300-3400 Hz PSTN bandpass) and upsample back.

    Preserves exact input sample length at `orig_sr` while removing spectral energy
    above ~3.4-4 kHz (critical for training robustness on 8 kHz call-center audio).
    """
    wav = np.asarray(waveform, dtype=np.float32)
    orig_len = wav.shape[0]
    if orig_len == 0:
        return wav.copy()

    down = resample_audio(wav, orig_sr, telephony_sr)

    if apply_bandpass and down.shape[0] > 16:
        nyq = telephony_sr / 2.0
        low = max(bandpass_low_hz / nyq, 1e-4)
        high = min(bandpass_high_hz / nyq, 0.99)
        if low < high:
            sos = butter(4, [low, high], btype="bandpass", output="sos")
            down = sosfilt(sos, down).astype(np.float32)

    up = resample_audio(down, telephony_sr, orig_sr)

    # Match exact original length (polyphase rounding can differ by +/- 1 sample)
    if up.shape[0] > orig_len:
        up = up[:orig_len]
    elif up.shape[0] < orig_len:
        up = np.pad(up, (0, orig_len - up.shape[0]), mode="constant")
    return up.astype(np.float32)


def apply_mulaw_codec(waveform: np.ndarray, *, mu: int = 255) -> np.ndarray:
    """Simulate G.711 mu-law 8-bit logarithmic companding quantization."""
    wav = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)
    if wav.size == 0:
        return wav.copy()

    mu_f = float(mu)
    # Compress [-1, 1] -> [-1, 1]
    encoded = np.sign(wav) * np.log1p(mu_f * np.abs(wav)) / np.log1p(mu_f)
    # Quantize to 256 discrete 8-bit levels ([-128, 127] / 128)
    quantized = np.round((encoded + 1.0) * 0.5 * mu_f) / mu_f * 2.0 - 1.0
    # Expand back to linear PCM
    decoded = np.sign(quantized) * (1.0 / mu_f) * (np.power(1.0 + mu_f, np.abs(quantized)) - 1.0)
    return np.clip(decoded, -1.0, 1.0).astype(np.float32)


def _generate_colored_noise(length: int, rng: np.random.Generator, pink: bool = True) -> np.ndarray:
    """Generate zero-mean white or mildly pink-shaped line/room noise."""
    white = rng.standard_normal(length).astype(np.float32)
    if not pink or length < 16:
        return white
    # Simple 1/sqrt(f) spectral tilt to resemble realistic line/ambient hum
    freqs = np.fft.rfftfreq(length)
    spectrum = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:] * length)
    shaped = np.fft.irfft(spectrum * scale, n=length).astype(np.float32)
    return shaped


def add_snr_noise(
    waveform: np.ndarray,
    *,
    snr_db: float,
    rng: np.random.Generator | None = None,
    noise: np.ndarray | None = None,
) -> np.ndarray:
    """Mix additive noise into `waveform` at the exact target SNR (in dB)."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        return wav.copy()

    sig_power = float(np.mean(wav * wav))
    if sig_power < 1e-12:
        return wav.copy()

    gen = rng or np.random.default_rng()
    if noise is None:
        use_pink = bool(gen.integers(0, 2))
        noise_arr = _generate_colored_noise(wav.shape[0], gen, pink=use_pink)
    else:
        noise_arr = np.asarray(noise, dtype=np.float32)
        if noise_arr.shape[0] < wav.shape[0]:
            reps = int(np.ceil(wav.shape[0] / max(noise_arr.shape[0], 1)))
            noise_arr = np.tile(noise_arr, reps)[: wav.shape[0]]
        else:
            start = int(gen.integers(0, noise_arr.shape[0] - wav.shape[0] + 1))
            noise_arr = noise_arr[start : start + wav.shape[0]]

    noise_power = float(np.mean(noise_arr * noise_arr))
    if noise_power < 1e-12:
        return wav.copy()

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise_arr * np.sqrt(target_noise_power / noise_power)
    mixed = wav + scaled_noise
    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


def apply_telephony_degradation(
    waveform: np.ndarray,
    *,
    config: TelephonyAugmentConfig | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Unconditionally apply full 8 kHz telephony channel degradation to a 16 kHz clip."""
    cfg = config or TelephonyAugmentConfig()
    gen = rng or np.random.default_rng()

    out = np.asarray(waveform, dtype=np.float32)
    if out.size == 0:
        return out.copy()

    # 1. Mild gain perturbation before codec so mu-law sees varied loudness
    gain_db = float(gen.uniform(cfg.gain_db_min, cfg.gain_db_max))
    out = np.clip(out * (10.0 ** (gain_db / 20.0)), -1.0, 1.0)

    # 2. Additive noise before channel encoding (microphone/background noise)
    if float(gen.random()) < cfg.noise_prob:
        snr_db = float(gen.uniform(cfg.snr_db_min, cfg.snr_db_max))
        out = add_snr_noise(out, snr_db=snr_db, rng=gen)

    # 3. 8 kHz narrowband resample + 300-3400 Hz PSTN bandpass
    out = apply_narrowband_8k(
        out,
        orig_sr=cfg.target_sr,
        telephony_sr=cfg.telephony_sr,
        bandpass_low_hz=cfg.bandpass_low_hz,
        bandpass_high_hz=cfg.bandpass_high_hz,
        apply_bandpass=cfg.apply_bandpass,
    )

    # 4. G.711 mu-law 8-bit companding quantization
    if cfg.apply_mulaw:
        out = apply_mulaw_codec(out, mu=cfg.mulaw_mu)

    return np.clip(out, -1.0, 1.0).astype(np.float32)


class TelephonyAugmenter:
    """Stochastic on-the-fly telephony augmenter for Stage 2 DataLoader / collator.

    Skips utterances that are already real telephony (`is_telephony=True`, e.g. Lwazi)
    so we don't double-degrade 8 kHz phone audio.
    """

    def __init__(
        self,
        config: TelephonyAugmentConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.config = config or TelephonyAugmentConfig()
        self.rng = np.random.default_rng(seed)

    def __call__(
        self,
        waveform: np.ndarray,
        *,
        is_telephony: bool = False,
    ) -> np.ndarray:
        if is_telephony or self.config.prob <= 0.0:
            return np.asarray(waveform, dtype=np.float32)
        if float(self.rng.random()) < self.config.prob:
            return apply_telephony_degradation(waveform, config=self.config, rng=self.rng)
        return np.asarray(waveform, dtype=np.float32)
