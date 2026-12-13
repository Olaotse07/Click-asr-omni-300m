"""Unit tests for 8 kHz narrowband, G.711 mu-law, and SNR telephony augmentation."""

import numpy as np

from click_asr.data.augment import (
    TelephonyAugmentConfig,
    TelephonyAugmenter,
    add_snr_noise,
    apply_mulaw_codec,
    apply_narrowband_8k,
)


def test_narrowband_8k_attenuates_high_frequencies_and_preserves_length():
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr  # 1.0s
    # Combine 1 kHz (in-band speech) + 6 kHz (above 4 kHz telephony Nyquist)
    sig_1k = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
    sig_6k = 0.5 * np.sin(2 * np.pi * 6000.0 * t)
    wav = (sig_1k + sig_6k).astype(np.float32)

    degraded = apply_narrowband_8k(wav, orig_sr=sr, telephony_sr=8000, apply_bandpass=True)
    assert degraded.shape == wav.shape
    assert degraded.dtype == np.float32

    freqs = np.fft.rfftfreq(sr, d=1.0 / sr)
    mag = np.abs(np.fft.rfft(degraded))
    mag_1k = mag[np.argmin(np.abs(freqs - 1000.0))]
    mag_6k = mag[np.argmin(np.abs(freqs - 6000.0))]
    # 6 kHz tone should be crushed relative to 1 kHz passband tone (>30 dB attenuation)
    assert mag_1k > 30.0 * mag_6k


def test_mulaw_codec_preserves_shape_and_bounds():
    rng = np.random.default_rng(0)
    wav = (0.4 * rng.standard_normal(4000)).astype(np.float32)
    out = apply_mulaw_codec(wav, mu=255)
    assert out.shape == wav.shape
    assert out.dtype == np.float32
    assert float(np.max(np.abs(out))) <= 1.0
    # G.711 mu-law should closely reconstruct speech-range amplitudes
    assert float(np.mean(np.abs(out - wav))) < 0.02


def test_add_snr_noise_matches_target_snr():
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    wav = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    rng = np.random.default_rng(123)
    target_snr = 15.0

    noisy = add_snr_noise(wav, snr_db=target_snr, rng=rng)
    noise_est = noisy - wav
    measured_snr = 10.0 * np.log10(np.mean(wav**2) / np.mean(noise_est**2))
    assert abs(measured_snr - target_snr) < 0.5


def test_telephony_augmenter_skips_real_telephony_and_is_deterministic():
    rng = np.random.default_rng(7)
    wav = (0.2 * rng.standard_normal(8000)).astype(np.float32)

    aug_a = TelephonyAugmenter(TelephonyAugmentConfig(prob=1.0), seed=99)
    aug_b = TelephonyAugmenter(TelephonyAugmentConfig(prob=1.0), seed=99)

    # Real telephony (Lwazi) must pass through untouched
    untouched = aug_a(wav, is_telephony=True)
    assert np.array_equal(untouched, wav)

    # Clean utterance with prob=1.0 must be deterministically degraded
    deg_a = aug_a(wav, is_telephony=False)
    deg_b = aug_b(wav, is_telephony=False)
    assert not np.array_equal(deg_a, wav)
    assert np.allclose(deg_a, deg_b)
